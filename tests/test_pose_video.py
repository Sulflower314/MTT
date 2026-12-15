import numpy as np
import pytest

from mtt.pipeline import _synthetic_sequence
from mtt.pose import DEFAULT_MODEL, MediaPipePoseBackend, extract_pose_sequence, register_pose_backend
from mtt.video import make_synthetic_video, read_video, write_annotated_video


def test_extraction_preserves_time_and_gaps(workspace):
    poses = _synthetic_sequence(5)
    video = make_synthetic_video(workspace / "短片.mp4", poses)
    timestamps = []

    class Backend:
        closed = False

        def estimate(self, image, timestamp_ms):
            timestamps.append(timestamp_ms)
            i = len(timestamps) - 1
            return None if i == 1 else poses.frames[i]

        def close(self):
            self.closed = True

    instance = Backend()
    register_pose_backend("test-missing", lambda: instance)
    sequence = extract_pose_sequence(video, "test-missing")
    assert instance.closed and timestamps == [0, 33, 67, 100, 133]
    assert sequence.frames[1].landmarks == []
    assert sequence.frames[2].timestamp == pytest.approx(2 / 30)
    assert sequence.frames[2].frame_index == 2
    target = write_annotated_video(video, workspace / "结果.mp4", sequence, [])
    output = list(read_video(target))
    assert len(output) == 5
    assert np.mean(abs(output[0][2].astype(float) - next(read_video(video))[2])) > 5


def test_bad_source_or_backend(workspace):
    with pytest.raises(RuntimeError, match="找不到视频"):
        list(read_video(workspace / "missing.mp4"))
    with pytest.raises(ValueError, match="未注册"):
        extract_pose_sequence("missing.mp4", "unknown")
    with pytest.raises(RuntimeError, match="姿态模型"):
        MediaPipePoseBackend(workspace / "missing.task")


def test_backend_closed_on_failure(workspace):
    video = make_synthetic_video(workspace / "clip.mp4", _synthetic_sequence(2))
    closed = []

    class Broken:
        def estimate(self, image, timestamp_ms):
            raise RuntimeError("推理中断")

        def close(self):
            closed.append(True)

    register_pose_backend("broken", Broken)
    with pytest.raises(RuntimeError, match="推理中断"):
        extract_pose_sequence(video, "broken")
    assert closed == [True]


@pytest.mark.skipif(not DEFAULT_MODEL.is_file(), reason="本地模型不存在")
def test_local_landmarker_on_blank_frames():
    backend = MediaPipePoseBackend()
    try:
        for ms in (0, 33):
            assert backend.estimate(np.zeros((240, 320, 3), np.uint8), ms) is None
    finally:
        backend.close()
