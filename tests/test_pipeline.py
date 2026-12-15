import csv
import json
from pathlib import Path

import cv2
import pytest

from mtt import analyze_video, register_pose_backend
from mtt.__main__ import main
from mtt.pipeline import _synthetic_sequence
from mtt.video import make_synthetic_video, read_video


def test_cli_demo_full_output(workspace):
    assert main(["demo", "--out", str(workspace)]) == 0
    report = json.loads((workspace / "report.json").read_text(encoding="utf-8"))
    assert report["frame_count"] == 90
    assert [s["label"] for s in report["strokes"]] == ["forehand", "backhand", "forehand"]
    assert len(report["output_files"]) == 6
    for path in report["output_files"].values():
        assert Path(path).stat().st_size > 0
    assert sum(1 for _ in read_video(workspace / "annotated.mp4")) == 90
    assert cv2.imread(str(workspace / "metrics.png")).shape[1] > 600
    assert all(c["alignment_path"] and c["suggestions"] for c in report["comparisons"])
    for name in ("report.html", "report.md"):
        text = (workspace / name).read_text(encoding="utf-8")
        for word in ("metrics.png", "annotated.mp4", "反手攻", "随挥", "改进建议", "膝角"):
            assert word in text
    with (workspace / "metrics.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert float(rows[1]["wrist_peak_speed"]) > 0
    assert rows[1]["label"] == "backhand"


def test_reference_video_end_to_end(workspace):
    seq = _synthetic_sequence(60)

    class Replay:
        def __init__(self):
            self.frames = iter(seq.frames)

        def estimate(self, image, timestamp_ms):
            return next(self.frames)

        def close(self):
            pass

    register_pose_backend("replay", Replay)
    source = make_synthetic_video(workspace / "source.mp4", seq)
    ref = make_synthetic_video(workspace / "ref.mp4", seq)
    report = analyze_video(source, workspace, ref, backend="replay")
    assert report.comparison.distance == 0
    assert [c.reference for c in report.comparisons] == ["参考视频第 1 拍", "参考视频第 2 拍"]
    assert report.comparisons[0].suggestions == []
    assert all(c.phase_distances["impact"]["elbow_angle"] == 0 for c in report.comparisons)
    forced = analyze_video(source, workspace, backend="replay", template="backhand")
    assert all(c.reference == "内置反手攻" for c in forced.comparisons)


def test_empty_detection_is_not_a_fake_stroke(workspace):
    class Empty:
        def estimate(self, image, timestamp_ms):
            return None

        def close(self):
            pass

    register_pose_backend("empty", Empty)
    path = make_synthetic_video(workspace / "clip.mp4", _synthetic_sequence(5))
    report = analyze_video(path, workspace, path, backend="empty")
    assert report.metrics == report.strokes == []
    assert report.comparison is None
    assert "未检测到人体" in report.metadata["notice"]
    assert "参考视频" in report.metadata["reference_notice"]
    assert Path(report.output_files["annotated_video"]).is_file()


def test_cli_failure_and_input_protection(workspace, capsys):
    with pytest.raises(SystemExit) as err:
        main(["analyze", str(workspace / "not-found.mp4")])
    assert err.value.code == 1
    assert "找不到视频" in capsys.readouterr().err
    source = workspace / "annotated.mp4"
    source.write_bytes(b"original")
    with pytest.raises(ValueError, match="覆盖"):
        analyze_video(source, workspace)
    assert source.read_bytes() == b"original"
