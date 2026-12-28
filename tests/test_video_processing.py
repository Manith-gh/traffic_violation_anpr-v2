import unittest
from typing import Iterator
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import app as app_module
from app import _process_video, _sample_video_frames


class VideoSamplingTests(unittest.TestCase):
    def test_samples_from_start_at_requested_stride(self) -> None:
        frames = [np.array([index]) for index in range(10)]

        sampled = list(_sample_video_frames(iter(frames), 3))

        self.assertEqual([int(frame[0]) for frame in sampled], [0, 3, 6, 9])

    def test_stride_one_keeps_every_frame(self) -> None:
        frames = [np.array([index]) for index in range(4)]

        sampled = list(_sample_video_frames(iter(frames), 1))

        self.assertEqual([int(frame[0]) for frame in sampled], [0, 1, 2, 3])

    def test_closing_sampler_closes_source_generator(self) -> None:
        closed = False

        def source_frames() -> Iterator[np.ndarray]:
            nonlocal closed
            try:
                yield np.zeros((1, 1, 3), dtype=np.uint8)
                yield np.ones((1, 1, 3), dtype=np.uint8)
            finally:
                closed = True

        sampled = _sample_video_frames(source_frames(), 1)
        next(sampled)
        sampled.close()

        self.assertTrue(closed)

    def test_video_processing_closes_source_when_streamlit_interrupts(self) -> None:
        class StreamlitInterrupt(BaseException):
            pass

        closed = False
        frame = np.zeros((2, 2, 3), dtype=np.uint8)

        def source_frames() -> Iterator[np.ndarray]:
            nonlocal closed
            try:
                yield frame
            finally:
                closed = True

        progress_bar = Mock()
        progress_bar.progress.side_effect = StreamlitInterrupt()
        with (
            patch.object(app_module, "ViolationDatabase"),
            patch.object(app_module, "TrafficViolationPipeline") as pipeline_class,
            patch.object(app_module.st, "empty", return_value=Mock()),
            patch.object(app_module.st, "progress", return_value=progress_bar),
        ):
            pipeline_class.return_value.process_frame.return_value = SimpleNamespace(
                frame=frame, new_violations=[]
            )
            with self.assertRaises(StreamlitInterrupt):
                _process_video(
                    source_frames(),
                    total_frames=1,
                    frame_stride=1,
                    confidence=0.35,
                    stop_line_y=0.72,
                    helmet_enabled=True,
                    triple_riding_enabled=True,
                    red_light_enabled=False,
                    signal_override="Force GREEN",
                    expected_travel_direction="Off",
                    fast_mode=True,
                )

        self.assertTrue(closed)

    def test_rejects_non_positive_stride(self) -> None:
        with self.assertRaises(ValueError):
            list(_sample_video_frames(iter(()), 0))


if __name__ == "__main__":
    unittest.main()
