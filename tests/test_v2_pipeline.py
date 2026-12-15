import csv
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import requests
import mtt.pose as pose

from mtt import ComputeConfig, analyze_video, demo, register_pose_backend
from mtt.__main__ import main
from mtt.coach_api import coach_player
from mtt.models import BallTrack, ComparisonResult, PlayerReport, Stroke, StrokeMetrics
from mtt.pipeline import _demo_player
from mtt.pose import scheduled_poses
from mtt.video import make_synthetic_video, read_video


class Pair:
    def __init__(self):
        self.poses = iter(zip(_demo_player(False).frames, _demo_player(True).frames))

    def estimate(self, image, timestamp_ms):
        return list(next(self.poses))[::-1]

    def close(self):
        pass


@pytest.fixture
def clip(workspace):
    register_pose_backend("pair", Pair)
    return make_synthetic_video(workspace / "pair.mp4", _demo_player(False), _demo_player(True))


def test_gpu_missing_and_hybrid_fallback(clip, workspace, monkeypatch):
    monkeypatch.setattr("mtt.pose.gpu_status", lambda: {"cuda": False, "ultralytics": False})
    monkeypatch.delenv("MTT_TEST_KEY", raising=False)
    with pytest.raises(RuntimeError, match="torch.*ultralytics"):
        analyze_video(clip, workspace, compute_config=ComputeConfig(mode="gpu"))
    config = ComputeConfig(mode="hybrid", api_key_env="MTT_TEST_KEY", ball_device="gpu")
    r = analyze_video(clip, workspace, backend="pair", compute_config=config, target_players="2")
    assert [p.player_id for p in r.players] == [2]
    assert r.metadata["pose_device"] == r.metadata["ball_device"] == "cpu"
    assert r.metadata["pose_fallback"] and r.metadata["ball_fallback"]
    assert r.metadata["coach_source"] == "local" and "Key" in r.metadata["coach_notice"]
    assert r.ball.contacts == {30: 2, 60: 2}
    assert not (workspace/"player_1_metrics.csv").exists()


def test_registered_gpu_and_cpu_override(clip):
    register_pose_backend("mock_gpu", Pair)
    info = {}
    config = ComputeConfig(mode="gpu", gpu_backend="mock_gpu")
    tracks = scheduled_poses(clip, config, "mediapipe", info)
    assert sorted(tracks) == [1, 2] and info["pose_device"] == "gpu"
    config = ComputeConfig(mode="hybrid", pose_device="cpu")
    with patch("mtt.pose.gpu_status", side_effect=AssertionError):
        scheduled_poses(clip, config, "pair", info)
    assert info["pose_device"] == "cpu"


def test_invalid_config_and_absent_player(clip, workspace):
    with pytest.raises(ValueError):
        ComputeConfig(mode="unknown")
    with pytest.raises(ValueError):
        ComputeConfig(mode="cpu", pose_device="gpu")
    with pytest.raises(ValueError, match="指定球员"):
        analyze_video(clip, workspace, backend="pair", target_players="3")


def test_api_coach_http_mock(clip, workspace, monkeypatch):
    monkeypatch.setenv("MTT_MOCK", "unit-test-only")
    cfg = ComputeConfig(mode="api", api_key_env="MTT_MOCK",
                        api_base_url="https://example.invalid/v1/", api_model="mock")
    with patch("mtt.coach_api.requests.post") as post:
        post.return_value.json.return_value = {"choices": [{"message": {"content": "慢放第 1 拍。"}}]}
        result = analyze_video(clip, workspace, backend="pair", compute_config=cfg,
                               target_players="2,1", enable_reid=True)
    assert post.call_count == 2 and result.metadata["pose_device"] == "cpu"
    url, = post.call_args.args
    payload = post.call_args.kwargs
    assert url == "https://example.invalid/v1/chat/completions"
    assert payload["headers"]["Authorization"] == "Bearer unit-test-only"
    assert payload["json"]["model"] == "mock" and not payload["allow_redirects"]
    prompt = json.loads(payload["json"]["messages"][1]["content"])
    assert prompt["player_id"] == 2 and prompt["strokes"][0]["dtw_errors"]["trunk_lean"] >= 0
    assert prompt["ball"]["spin"] and "feature_series" not in prompt["strokes"][0]["metrics"]
    assert str(clip) not in json.dumps(prompt)
    for name in ("report.json", "report.html", "report.md"):
        text = (workspace/name).read_text(encoding="utf8")
        assert "unit-test-only" not in text and "慢放第 1 拍" in text
    assert all(p.metadata["coach_source"] == "api" for p in result.players)


@pytest.mark.parametrize("mode,enabled,key,error", [
    ("cpu", True, True, None), ("api", False, True, None), ("api", True, False, None),
    ("api", True, True, requests.Timeout()), ("hybrid", True, True, requests.ConnectionError()),
    ("api", True, True, ValueError()), ("api", True, True, KeyError())])
def test_rule_fallback(mode, enabled, key, error, monkeypatch):
    config = ComputeConfig(mode=mode, enable_api_coach=enabled, api_key_env="MTT_MOCK")
    monkeypatch.setenv("MTT_MOCK", "unit-test-only" if key else "")
    player = PlayerReport(1, 30, 3, [Stroke(0, 1, 2)], [StrokeMetrics()],
                          ComparisonResult(suggestions=["规则建议"]), [None])
    with patch("mtt.coach_api.requests.post", side_effect=error) as post:
        coach_player(player, BallTrack(), config)
    assert post.call_count == int(error is not None)
    assert player.coach == "规则建议" and player.metadata["coach_source"] == "local"


def test_demo_multiplayer_files_and_contacts(workspace):
    report = demo(workspace, enable_reid=True)
    assert [len(p.metrics) for p in report.players] == [3, 2]
    assert report.strokes == report.players[0].strokes
    assert report.ball.bounces == [10, 25, 40, 55, 70, 85]
    assert len(report.ball.crossings) == 6 and 5 < report.ball.speed_m_s < 6
    assert report.ball.spin == "topspin" and "弹台速度比" in report.ball.spin_reason
    assert report.ball.contacts == {15: 1, 30: 2, 45: 1, 60: 2, 75: 1}
    for player in report.players:
        with Path(player.output_files["csv"]).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len(player.metrics)
        assert all(row["impact_source"] == "ball_contact" and row["ankle_angle"] for row in rows)
        assert Path(player.output_files["chart"]).stat().st_size > 500
    assert sum(1 for _ in read_video(workspace/"annotated.mp4")) == 90
    for name in ("report.md", "report.html"):
        text = (workspace/name).read_text(encoding="utf-8")
        assert all(k in text for k in ("1 号球员", "2 号球员", "球路触拍", "过网", "topspin", "腕角"))


def test_cli_analyze_options_and_wrist_fallback(clip, workspace, monkeypatch):
    monkeypatch.setitem(pose._BACKENDS, "mediapipe", lambda **kwargs: Pair())
    with patch("mtt.coach_api.requests.post") as post:
        assert main(["analyze", str(clip), "--compute-mode", "api", "--no-api-coach",
                     "--players", "2", "--no-track-ball", "--reid", "--out", str(workspace)]) == 0
    post.assert_not_called()
    data = json.loads((workspace/"report.json").read_text(encoding="utf-8"))
    assert data["ball"] is None and data["metadata"]["enable_reid"]
    assert len(data["players"]) == 1 and data["players"][0]["player_id"] == 2
    assert all(s["raw_impact_frame"] == s["impact_frame"] and s["impact_source"] == "wrist_peak"
               for s in data["strokes"])


def test_streamlit_player_switch_and_controls(workspace, monkeypatch):
    from types import SimpleNamespace
    with patch("tempfile.TemporaryDirectory", return_value=SimpleNamespace(name=str(workspace))):
        from streamlit.testing.v1 import AppTest

    script = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.chdir(workspace)
    app = AppTest.from_file(str(script), default_timeout=30).run()

    def box(label):
        return next(b for b in app.selectbox if b.label == label)

    assert box("计算模式").options == ["CPU", "GPU", "API", "混合"]
    box("计算模式").select("混合").run()
    assert any(c.label == "启用云端教练点评" for c in app.checkbox)
    next(c for c in app.checkbox if c.label == "外观防串号").check()
    app.button[1].click().run()
    assert not app.error and not app.exception
    assert app.session_state["result"][0].metadata["enable_reid"]
    assert any("球速" in c.value for c in app.caption)
    assert any("球路触拍校核" in c.value for c in app.caption)
    box("查看球员").select("2 号球员").run()
    assert not app.exception and app.metric[0].value == "2"
    box("目标球员").select("1 号")
    next(c for c in app.checkbox if c.label == "球追踪").uncheck()
    app.button[1].click().run()
    assert not app.error and not app.exception
    assert box("查看球员").options == ["1 号球员"]
    assert any("采用腕速峰值" in c.value for c in app.caption)
