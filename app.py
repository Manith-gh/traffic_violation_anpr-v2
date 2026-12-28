"""Streamlit dashboard for uploaded traffic video/image review and e-challan records."""

from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path, PureWindowsPath
from typing import Any, Generator, Iterator, Literal, cast

import cv2
import numpy as np
import streamlit as st

if __package__:
    from .config import (
        DATABASE_PATH,
        DEFAULT_CONFIDENCE,
        DEFAULT_STOP_LINE_Y,
        EVIDENCE_DIR,
        HELMET_MODEL_PATH,
        VIOLATION_TYPES,
    )
    from .database import ViolationDatabase
    from .pipeline import TrafficViolationPipeline
else:
    from config import (
        DATABASE_PATH,
        DEFAULT_CONFIDENCE,
        DEFAULT_STOP_LINE_Y,
        EVIDENCE_DIR,
        HELMET_MODEL_PATH,
        VIOLATION_TYPES,
    )
    from database import ViolationDatabase
    from pipeline import TrafficViolationPipeline

LOGGER = logging.getLogger(__name__)
SignalOverride = Literal["Auto", "Force RED", "Force GREEN"]
TravelDirection = Literal[
    "Auto (Majority flow)",
    "Off",
    "Left to right",
    "Right to left",
    "Top to bottom",
    "Bottom to top",
]
PROJECT_DIR = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def _process_single_image(
    image_bytes: bytes,
    *,
    confidence: float,
    helmet_enabled: bool,
    triple_riding_enabled: bool,
    expected_travel_direction: TravelDirection,
) -> None:
    """Run single-frame detection directly on an uploaded PNG/JPEG photo."""
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if frame is None:
        st.error("Unable to decode the uploaded image file.")
        return

    database = ViolationDatabase(DATABASE_PATH, EVIDENCE_DIR)
    try:
        processor = TrafficViolationPipeline(
            database=database,
            confidence=confidence,
            enable_helmet_detection=helmet_enabled,
            enable_triple_riding_detection=triple_riding_enabled,
            enable_red_light_detection=False,
            expected_travel_direction=expected_travel_direction,
        )
    except Exception as error:
        LOGGER.exception("Could not initialize detection pipeline")
        st.error(f"Could not initialize detection models: {error}")
        return

    output = processor.process_image(frame)
    st.image(
        cv2.cvtColor(output.frame, cv2.COLOR_BGR2RGB),
        channels="RGB",
        caption="Image analysis result",
        use_container_width=True,
    )
    if output.new_violations:
        st.subheader("Candidate violations detected")
        for event in output.new_violations:
            st.warning(
                f"{event['violation_type']} · Vehicle #{event['tracker_id']}"
            )
            st.caption(
                f"Plate: {event['plate_number'] or 'Not recognized'} · "
                f"OCR confidence: {event['ocr_confidence']:.2f}"
            )
        st.success(
            f"Image analysis complete. {len(output.new_violations)} candidate "
            "violation(s) recorded."
        )
    else:
        st.info("Image analysis complete. No candidate violations were detected.")


def _video_frames(
    video_path: Path,
    start_time: float = 0.0,
    end_time: float | None = None,
) -> Iterator[np.ndarray]:
    if start_time < 0 or (end_time is not None and end_time <= start_time):
        raise ValueError("Video end time must be greater than its non-negative start time")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"Unable to open video file: {video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        start_frame = int(start_time * fps) if fps > 0 else 0
        end_frame = int(end_time * fps) if fps > 0 and end_time is not None else None
        if fps > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            frame_index = int(capture.get(cv2.CAP_PROP_POS_FRAMES))
        else:
            capture.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000)
            frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if end_frame is not None and frame_index >= end_frame:
                break
            yield frame
            frame_index += 1
    finally:
        capture.release()


def _video_frame_count(
    video_path: Path,
    start_time: float = 0.0,
    end_time: float | None = None,
) -> int | None:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"Unable to open video file: {video_path}")
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if frame_count <= 0:
            return None
        if fps <= 0:
            return frame_count
        start_frame = min(int(start_time * fps), frame_count)
        end_frame = (
            min(int(end_time * fps), frame_count)
            if end_time is not None
            else frame_count
        )
        return max(0, end_frame - start_frame)
    finally:
        capture.release()


def _sample_video_frames(
    frames: Iterator[np.ndarray], frame_stride: int
) -> Generator[np.ndarray, None, None]:
    if frame_stride < 1:
        raise ValueError("Frame stride must be at least 1")
    try:
        for frame_index, frame in enumerate(frames):
            if frame_index % frame_stride == 0:
                yield frame
    finally:
        close_frames = getattr(frames, "close", None)
        if callable(close_frames):
            close_frames()


def _process_video(
    frames: Iterator[np.ndarray],
    *,
    total_frames: int | None,
    frame_stride: int,
    confidence: float,
    stop_line_y: float,
    helmet_enabled: bool,
    triple_riding_enabled: bool,
    red_light_enabled: bool,
    signal_override: SignalOverride,
    expected_travel_direction: TravelDirection,
    fast_mode: bool,
) -> None:
    database = ViolationDatabase(DATABASE_PATH, EVIDENCE_DIR)
    try:
        processor = TrafficViolationPipeline(
            database=database,
            confidence=confidence,
            stop_line_y=stop_line_y,
            enable_helmet_detection=helmet_enabled,
            enable_triple_riding_detection=triple_riding_enabled,
            enable_red_light_detection=red_light_enabled,
            signal_override=signal_override,
            expected_travel_direction=expected_travel_direction,
        )
    except Exception as error:
        LOGGER.exception("Could not initialize detection pipeline")
        st.error(f"Could not initialize detection models: {error}")
        return

    events_placeholder = st.empty()
    preview_placeholder = st.empty()
    progress_bar = st.progress(0, text="Initializing video processing...")
    progress_message = st.empty()
    detected_events: list[dict[str, Any]] = []
    frame_count = 0
    processed_total = (
        (total_frames + frame_stride - 1) // frame_stride
        if total_frames
        else None
    )
    started_at = time.perf_counter()
    update_interval = max(1, processed_total // 100) if processed_total else 30
    sampled_frames = _sample_video_frames(frames, frame_stride)
    try:
        for frame in sampled_frames:
            output = processor.process_frame(frame)
            frame_count += 1
            preview_interval = 15 if fast_mode else 1
            if frame_count == 1 or frame_count % preview_interval == 0:
                preview_placeholder.image(
                    cv2.cvtColor(output.frame, cv2.COLOR_BGR2RGB),
                    channels="RGB",
                    caption="Processing preview",
                    use_container_width=True,
                )
            if (
                frame_count == 1
                or frame_count % update_interval == 0
                or frame_count == processed_total
            ):
                elapsed = time.perf_counter() - started_at
                fps = frame_count / elapsed if elapsed > 0 else 0.0
                if processed_total:
                    fraction = min(frame_count / processed_total, 1.0)
                    remaining = max(processed_total - frame_count, 0)
                    eta_seconds = remaining / fps if fps > 0 else 0.0
                    progress_bar.progress(
                        fraction,
                        text=(
                            f"Analyzing {frame_count:,} of {processed_total:,} "
                            f"sampled frames (every {frame_stride})"
                        ),
                    )
                    progress_message.caption(
                        f"{fps:.1f} frames/sec · "
                        f"about {eta_seconds / 60:.1f} min remaining"
                    )
                else:
                    progress_message.info(
                        f"Processed {frame_count:,} frames · {fps:.1f} frames/sec"
                    )
            if output.new_violations:
                detected_events.extend(output.new_violations)
                with events_placeholder.container():
                    st.subheader("Candidate violations detected")
                    for event in detected_events:
                        st.warning(
                            f"{event['violation_type']} · "
                            f"Tracker #{event['tracker_id']}"
                        )
                        st.caption(
                            f"Plate: {event['plate_number'] or 'Not recognized'} · "
                            f"OCR confidence: {event['ocr_confidence']:.2f}"
                        )
                    st.image(
                        cv2.cvtColor(output.frame, cv2.COLOR_BGR2RGB),
                        channels="RGB",
                        caption="Evidence frame — verify before taking action",
                        use_container_width=True,
                    )
        if frame_count == 0:
            st.warning("The selected video did not contain readable frames.")
        else:
            progress_bar.progress(1.0, text=f"Processed {frame_count:,} frames")
        if frame_count and detected_events:
            st.success(
                f"Processing complete. {len(detected_events)} candidate "
                "violation(s) recorded for this video. Please review the evidence."
            )
        elif frame_count:
            st.info("Processing complete. No candidate violations were detected.")
    except Exception as error:
        LOGGER.exception("Video processing stopped unexpectedly")
        st.error(f"Video processing failed: {error}")
    finally:
        sampled_frames.close()


def _render_records(database: ViolationDatabase) -> None:
    st.subheader("🧾 E-Challan Records")

    _, clear_col = st.columns([5, 1])
    with clear_col:
        confirmed = st.checkbox("Confirm delete")
        if st.button("🗑 Clear Database", disabled=not confirmed, use_container_width=True):
            database.clear()
            st.success("All records cleared.")
            st.rerun()

    col_search, col_type = st.columns([3, 2])
    with col_search:
        search = st.text_input("🔍 Search plate, vehicle type, or tracker ID", label_visibility="collapsed", placeholder="Search plate, vehicle type, or tracker ID…")
    with col_type:
        selected_type = st.selectbox("Violation type", ["All", *VIOLATION_TYPES], label_visibility="collapsed")

    records = database.list_violations(search=search, violation_type=selected_type)
    if not records:
        st.info("No matching e-challan records found.")
    else:
        total = len(records)
        plates_read = sum(1 for r in records if r.get("plate_number"))
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Challans", total)
        m2.metric("Plates Identified", plates_read)
        m3.metric("Pending Plate OCR", total - plates_read)

        st.divider()

        with st.expander("📋 Full table view", expanded=False):
            table_records = [
                {
                    "Record ID": record["id"],
                    "Timestamp": record["timestamp"],
                    "Violation": record["violation_type"],
                    "Tracking ID": record["tracker_id"],
                    "Vehicle Type": record["vehicle_type"],
                    "Plate Number": record["plate_number"],
                    "OCR Confidence": record["ocr_confidence"],
                    "Evidence Frame": record["frame_image_path"],
                    "Plate Image": record["plate_image_path"],
                }
                for record in records
            ]
            st.dataframe(table_records, use_container_width=True, hide_index=True)

        st.markdown("#### 📌 Challan Details")
        for record in records:
            plate = record["plate_number"] or "—"
            vtype = record.get("vehicle_type", "vehicle").capitalize()
            viol = record["violation_type"]
            ts_raw = record["timestamp"]
            try:
                from datetime import datetime as _dt
                ts = _dt.fromisoformat(str(ts_raw)).strftime("%d %b %Y, %I:%M %p")
            except Exception:
                ts = str(ts_raw)
            conf = float(record.get("ocr_confidence") or 0)
            tid = record["tracker_id"]
            rid = record["id"]

            with st.container(border=True):
                hdr_col, badge_col = st.columns([4, 1])
                with hdr_col:
                    st.markdown(
                        f"**#{rid} · {viol}**  \n"
                        f"🚗 {vtype} &nbsp;|&nbsp; 🕐 {ts} &nbsp;|&nbsp; Tracker #{tid}"
                    )
                with badge_col:
                    if plate != "—":
                        st.success(plate)
                    else:
                        st.warning("No plate")

                img_col, detail_col = st.columns([3, 2])
                # Resolve by file name so a copied project still finds evidence.
                frame_path = EVIDENCE_DIR / PureWindowsPath(record["frame_image_path"]).name
                plate_path = EVIDENCE_DIR / PureWindowsPath(record["plate_image_path"]).name
                with img_col:
                    if frame_path.is_file():
                        st.image(str(frame_path), caption="Evidence frame", use_container_width=True)
                with detail_col:
                    st.markdown(
                        f"**Plate:** `{plate}`  \n"
                        f"**OCR Confidence:** {conf:.0%}  \n"
                        f"**Vehicle Type:** {vtype}  \n"
                        f"**Tracker ID:** #{tid}  \n"
                        f"**Record ID:** #{rid}"
                    )
                    if plate_path.is_file():
                        st.image(str(plate_path), caption="Plate crop", use_container_width=True)

    st.divider()
    dl_col, _ = st.columns([3, 1])
    with dl_col:
        st.download_button(
            "⬇ Download CSV",
            data=database.records_to_csv(records),
            file_name="traffic_violations.csv",
            mime="text/csv",
            use_container_width=True,
        )


def main() -> None:
    """Render the Streamlit dashboard."""
    st.set_page_config(
        page_title="Traffic Violation ANPR",
        page_icon="🚦",
        layout="wide",
    )
    st.title("Traffic Violation Video & Image Review")
    st.caption(
        "Review possible helmet, passenger-count, direction, and red-light "
        "violations in uploaded footage or images. Automated detections are only "
        "candidates and must be verified by a person."
    )
    database = ViolationDatabase(DATABASE_PATH, EVIDENCE_DIR)

    with st.sidebar:
        st.header("Processing settings")
        uploaded_video = st.file_uploader(
            "Upload traffic video or image",
            type=["mp4", "avi", "mov", "png", "jpg", "jpeg"],
            help="Processed locally. Supports video clips and PNG/JPG traffic photos.",
        )

        with st.expander("⚙️ Advanced Settings", expanded=False):
            start_time = st.number_input(
                "Start Time (sec)",
                min_value=0.0,
                value=0.0,
                step=1.0,
                help="Begin processing at this time in the uploaded video.",
            )
            end_time = st.number_input(
                "End Time (sec)",
                min_value=0.0,
                value=0.0,
                step=1.0,
                help="Stop at this time; 0 processes through the end of the video.",
            )
            fast_mode = st.checkbox(
                "Fast Mode (Update preview every 15 frames)",
                value=True,
                help="Update the live preview less often while still analyzing every selected frame.",
            )
            helmet_enabled = st.checkbox("Enable Helmet Detection", value=True)
            if helmet_enabled and not HELMET_MODEL_PATH.is_file():
                st.warning(
                    "Helmet detection needs helmet_model.pt in the project root "
                    "with helmet and non-helmet classes. No helmet model is installed."
                )
            triple_riding_enabled = st.checkbox(
                "Enable Triple-Riding Detection", value=True
            )
            expected_travel_direction = cast(
                TravelDirection,
                st.selectbox(
                    "Expected motorcycle travel direction",
                    [
                        "Auto (Majority flow)",
                        "Off",
                        "Left to right",
                        "Right to left",
                        "Top to bottom",
                        "Bottom to top",
                    ],
                    help=(
                        "Auto infers the normal traffic direction from the majority of "
                        "moving vehicles. Selecting a specific direction skips flow "
                        "estimation for faster processing from frame 1."
                    ),
                ),
            )
            if expected_travel_direction == "Off":
                st.warning(
                    "Wrong-way detection is disabled. Select Auto or a traffic "
                    "direction to enable this check."
                )

            st.divider()
            st.markdown("**Fixed-camera red-light settings**")
            red_light_enabled = st.checkbox(
                "Enable Red-Light Detection", value=True
            )
            st.caption(
                "Signal and stop-line checks may be unreliable in handheld or "
                "oblique phone footage."
            )
            stop_line_y = st.slider(
                "Stop-line Y position",
                min_value=0.10,
                max_value=0.95,
                value=float(DEFAULT_STOP_LINE_Y),
                step=0.01,
                help="Position as a fraction of frame height.",
            )
            signal_override = cast(
                SignalOverride,
                st.selectbox(
                    "Traffic light override", ["Auto", "Force RED", "Force GREEN"]
                ),
            )
            st.divider()

            confidence = st.slider(
                "Detection confidence threshold",
                min_value=0.05,
                max_value=0.95,
                value=float(DEFAULT_CONFIDENCE),
                step=0.05,
            )
            st.caption(
                "Plate OCR runs only for vehicles that trigger a candidate violation; "
                "small or blurred plates may not be readable."
            )
            frame_stride = st.select_slider(
                "Frame sampling",
                options=[1, 2, 3, 4],
                value=1,
                format_func=lambda value: (
                    "Every frame" if value == 1 else f"Every {value} frames"
                ),
                help=(
                    "Sampling fewer frames speeds up processing but can miss brief "
                    "events. Choose Every frame for the most complete analysis."
                ),
            )

        start_processing = st.button(
            "Start processing", type="primary", use_container_width=True
        )

    live_tab, records_tab = st.tabs(["Live Processing", "E-Challan Records"])
    with live_tab:
        st.markdown("#### Live processing")
        if start_processing:
            selected_end_time = end_time if end_time > 0 else None
            if selected_end_time is not None and selected_end_time <= start_time:
                st.warning("End Time (sec) must be greater than Start Time (sec).")
                st.stop()
            if uploaded_video is not None:
                suffix = Path(uploaded_video.name).suffix.lower() or ".mp4"
                if suffix in IMAGE_EXTENSIONS:
                    _process_single_image(
                        uploaded_video.getvalue(),
                        confidence=confidence,
                        helmet_enabled=helmet_enabled,
                        triple_riding_enabled=triple_riding_enabled,
                        expected_travel_direction=expected_travel_direction,
                    )
                else:
                    temp_path: Path | None = None
                    try:
                        with tempfile.NamedTemporaryFile(
                            suffix=suffix, delete=False
                        ) as temporary:
                            temporary.write(uploaded_video.getbuffer())
                            temp_path = Path(temporary.name)
                        total_frames = _video_frame_count(
                            temp_path, start_time, selected_end_time
                        )
                        _process_video(
                            _video_frames(temp_path, start_time, selected_end_time),
                            total_frames=total_frames,
                            frame_stride=frame_stride,
                            confidence=confidence,
                            stop_line_y=stop_line_y,
                            helmet_enabled=helmet_enabled,
                            triple_riding_enabled=triple_riding_enabled,
                            red_light_enabled=red_light_enabled,
                            signal_override=signal_override,
                            expected_travel_direction=expected_travel_direction,
                            fast_mode=fast_mode,
                        )
                    finally:
                        if temp_path and temp_path.exists():
                            temp_path.unlink()
            else:
                st.warning("Please upload a traffic video or image first.")
        else:
            st.info(
                "Choose a video or image and press **Start processing**. Custom model weights "
                "are optional; default vehicle detection uses YOLOv8n."
            )
        st.metric("Saved records (all videos)", database.count_violations())
        st.caption(
            "This is the database-wide total. The processing result above counts "
            "only records from the current file."
        )

    with records_tab:
        _render_records(database)


if __name__ == "__main__":
    main()