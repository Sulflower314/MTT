"""跨模块回归，使用可复现的双人轨迹和本地视频。"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from mtt import ComputeConfig, analyze_video, register_pose_backend
from mtt.__main__ import main
from mtt.pipeline import _demo_player
from mtt.pose import scheduled_analysis
from mtt.video import make_synthetic_video


class Pair:
    def __init__(self, **kwargs):
        self.frames = iter(zip(_demo_player(True).frames, _demo_player(False).frames))

    def estimate(self, image, timestamp_ms):
        return list(next(self.frames))

    def close(self):
        pass


@pytest.fixture
def clip(workspace):
    register_pose_backend("v3pair", Pair)
    return make_synthetic_video(workspace / "pair.mp4", _demo_player(False), _demo_player(True))


@pytest.mark.parametrize("options", [
    dict(pose_conf=1.2), dict(ball_conf=float("nan")), dict(ball_imgsz=-1),
    dict(max_players=0), dict(court_roi=(4, 8, 2, 10)), dict(preview_ids=(1, 1)),
])
def test_config_bounds(options):
    with pytest.raises(ValueError):
        ComputeConfig(**options)


def test_causal_order_and_diagnostics(clip, workspace, monkeypatch):
    from mtt import pipeline

    calls = []

    def record(name):
        original = getattr(pipeline, name)

        def wrapper(*args, **kwargs):
            calls.append(name)
            if name == "refine_sequences":
                assert sorted(args[1]) == [1, 2]
                return args[1]
            if name == "detect_ball":
                assert sorted(kwargs["players"]) == [1, 2]
                assert kwargs["court"].table_bbox is not None
            return original(*args, **kwargs)

        monkeypatch.setattr(pipeline, name, wrapper)

    for name in ("detect_court", "scheduled_analysis", "refine_sequences", "smooth_sequence",
                 "detect_ball", "segment_strokes", "refine_impacts"):
        record(name)
    cfg = ComputeConfig(court_roi=(120, 280, 520, 307), refine_pose=True)
    report = analyze_video(clip, workspace, backend="v3pair", compute_config=cfg, target_players="2")
    assert calls == ["detect_court", "scheduled_analysis", "refine_sequences",
                     "smooth_sequence", "smooth_sequence", "detect_ball",
                     "segment_strokes", "refine_impacts"]
    assert [p.player_id for p in report.players] == [2]
    data = json.loads(Path(report.output_files["json"]).read_text(encoding="utf8"))
    assert data["court"]["source"] == "manual"
    diag = data["ball"]["diagnostics"]
    assert diag["total_frames"] == 90
    assert diag["detected_frames"] == sum(not p.predicted for p in report.ball.points) > 0
    assert diag["detection_rate"] == pytest.approx(diag["detected_frames"] / 90)
    for key in ("html", "markdown"):
        text = Path(report.output_files[key]).read_text(encoding="utf8")
        assert "球台" in text and "检出率" in text and "静态" in text


def test_cli_preview_selection_and_flags(clip, workspace, monkeypatch):
    from mtt import pose
    monkeypatch.setitem(pose._BACKENDS, "mediapipe", Pair)
    with patch("mtt.__main__.analyze_video", wraps=analyze_video) as analyze:
        main(["analyze", str(clip), "--out", str(workspace), "--preview-ids", "2",
              "--court-roi", "120", "280", "520", "307", "--max-players", "1",
              "--pose-imgsz", "768", "--pose-conf", ".4", "--ball-imgsz", "960",
              "--ball-conf", ".2", "--no-smooth-landmarks", "--no-ball-roi-zoom"])
        cfg = analyze.call_args.kwargs["compute_config"]
    assert (cfg.pose_imgsz, cfg.pose_conf, cfg.ball_imgsz, cfg.ball_conf) == (768, .4, 960, .2)
    assert not cfg.smooth_landmarks and not cfg.ball_roi_zoom
    data = json.loads((workspace / "report.json").read_text(encoding="utf8"))
    assert [p["player_id"] for p in data["players"]] == [2]


def test_ball_failure_closes_detector_and_reuses_poses(clip, workspace):
    class Broken:
        device = "gpu"
        closed = False

        def detect(self, image):
            raise RuntimeError("inference failed")

        def close(self):
            self.closed = True

    detector = Broken()
    cfg = ComputeConfig(mode="hybrid", pose_device="cpu", enable_api_coach=False)
    with patch("mtt.pipeline.scheduled_analysis", wraps=scheduled_analysis) as extract:
        report = analyze_video(clip, workspace, backend="v3pair", compute_config=cfg,
                               ball_detector_factory=lambda: detector)
    assert detector.closed and extract.call_count == 1
    assert "inference failed" in report.metadata["ball_fallback"]
    assert report.metadata["ball_device"] == "cpu" and report.ball.points


def test_preview_to_report(clip, workspace, monkeypatch):
    from mtt import pose
    with patch("tempfile.TemporaryDirectory", return_value=SimpleNamespace(name=str(workspace))):
        from streamlit.testing.v1 import AppTest
    monkeypatch.setitem(pose._BACKENDS, "mediapipe", Pair)
    script = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.chdir(workspace)
    app = AppTest.from_file(str(script), default_timeout=30).run()
    app.file_uploader[0].set_value(("pair.mp4", clip.read_bytes(), "video/mp4"))
    app.run()
    next(b for b in app.button if "预览" in b.label).click().run()
    assert not app.error and not app.exception
    app.multiselect[0].select("2").run()
    app.button[0].click().run()
    assert not app.error and not app.exception
    report = app.session_state["result"][0]
    assert [p.player_id for p in report.players] == [2]
    assert any("诊断" in box.label for box in app.expander)
