"""时间坐标、区间推理和跨段资源生命周期。"""

import pytest

from mtt import pose
from mtt.ball import MotionDetector, TrackNetBallDetector, track_ball
from mtt.models import ClipConfig, ComputeConfig, FrameSpan, TimelineMap, VideoInfo
from mtt.pipeline import _synthetic_sequence
from mtt.video import make_synthetic_video


def test_three_clocks_and_missing_frames():
    spans = [FrameSpan(8, 10), FrameSpan(10, 13), FrameSpan(600, 604)]
    timeline = TimelineMap(spans, 29.97)
    assert timeline.frame_count == 9
    assert timeline.original_to_local(10) == (1, 0)
    for compact, original in enumerate([8, 9, 10, 11, 12, 600, 601, 602, 603]):
        assert timeline.local_to_original(*timeline.original_to_local(original)) == original
        assert timeline.compact_to_original(compact) == original
        assert timeline.original_to_compact(original) == compact
        assert timeline.compact_to_original_sec(compact / timeline.fps) == original / timeline.fps
        assert timeline.original_to_compact_sec(original / timeline.fps) == compact / timeline.fps
    for gap in (0, 7, 13, 599, 604):
        assert timeline.original_to_compact(gap) is None
        assert timeline.original_to_compact_sec(gap / timeline.fps) is None
    with pytest.raises(ValueError):
        TimelineMap([spans[1], spans[0]], 30)
    with pytest.raises(IndexError):
        timeline.local_to_original(0, 2)
    with pytest.raises(IndexError):
        timeline.compact_to_original(9)


def test_half_open_fractional_bounds():
    video = VideoInfo(30, 100, 640, 480)
    assert ClipConfig(.01, 1.1).frame_span(video) == FrameSpan(1, 33)
    assert ClipConfig(3, 100).frame_span(video) == FrameSpan(90, 100)
    with pytest.raises(ValueError):
        ClipConfig(4).frame_span(video)


@pytest.mark.parametrize("settings", [
    {"end_sec": 0}, {"preview_sec": float("nan")}, {"pad_before_sec": -1},
    {"preset": "unknown"}, {"selected_rallies": (2, 2)}, {"force_keep_spans": [(4, 4)]},
])
def test_invalid_clip(settings):
    with pytest.raises(ValueError):
        ClipConfig(**settings)


def test_segment_model_lifetimes_and_local_time(workspace, monkeypatch):
    path = make_synthetic_video(workspace / "short.mp4", _synthetic_sequence(16))
    calls = []

    class Backend:
        def __init__(self):
            calls.append("load")

        def estimate(self, image, timestamp_ms):
            return None

        def close(self):
            calls.append("close")

    class Detector(Backend):
        device = "gpu"

        def detect(self, image):
            return []

        def reset(self):
            calls.append("reset")

    monkeypatch.setitem(pose._BACKENDS, "test-gpu", Backend)
    monkeypatch.setattr(pose, "gpu_status", lambda: {"cuda": True})
    config = ComputeConfig(mode="gpu", gpu_backend="test-gpu")
    with pose.InferenceSession() as session:
        for span in (FrameSpan(1, 4), FrameSpan(10, 16)):
            info = {}
            seqs, _ = pose.scheduled_analysis(path, config, "", info, session=session, frame_span=span)
            seq = seqs[0]
            assert [f.frame_index for f in seq.frames] == list(range(len(span)))
            assert seq.frames[0].timestamp == 0
            detector = session.ball_detector(config, info, Detector)
            track = track_ball(path, seq, detector=detector, frame_span=span)
            assert track.diagnostics.total_frames == len(span)
        assert calls == ["load", "load", "reset"]
    assert calls[-2:] == ["close", "close"]


def test_reset_clears_temporal_ball_history():
    tracknet = TrackNetBallDetector.__new__(TrackNetBallDetector)
    tracknet.tail = [object(), object()]
    tracknet.reset()
    assert tracknet.tail == []
    detector = MotionDetector()
    old = detector._motion
    detector.reset()
    assert detector._motion is not old
