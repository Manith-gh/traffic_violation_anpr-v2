import numpy as np

from pipeline import TrafficViolationPipeline


def test_two_motorcycles_never_share_an_id():
    p = TrafficViolationPipeline.__new__(TrafficViolationPipeline)
    p.motorcycle_track_aliases, p.motorcycle_track_states = {}, {}
    box = np.array([[100.0, 100.0, 200.0, 200.0]])
    two = np.array([box[0], [500.0, 100.0, 600.0, 200.0]])
    for frame, boxes, ids in ((1, box, [10]), (2, box, [12]), (3, two, [10, 12])):
        p.frame_number = frame
        result = p._stabilize_motorcycle_tracker_ids(
            boxes, np.full(len(ids), 3), np.array(ids)
        )
    assert len(set(result.tolist())) == 2
