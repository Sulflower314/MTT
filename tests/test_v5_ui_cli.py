"""V5 CLI、报告、网页预览与密钥作用域。"""

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
import pytest

from mtt import (AnalysisReport, ApiCalibrationResult, CourtGeometry, PreviewAnchor,
                 RallySegment, SceneSegment, TECHNIQUES, VideoInfo, VideoScanResult,
                 __main__ as cli, api_calibration, pipeline, rally, reporting, tracker, video)


@pytest.mark.parametrize("provider,model,env", [
    ("openai", "gpt-4o-mini", "OPENAI_API_KEY"),
    ("deepseek", "deepseek-chat", "DEEPSEEK_API_KEY"),
    ("custom", "custom-vision", "TEST_ENV"),
])
def test_cli(monkeypatch, provider, model, env):
    analyze = Mock(return_value=AnalysisReport("input.mp4", 30, 60))
    monkeypatch.setattr(cli, "analyze_video", analyze)
    args = ["analyze", "input.mp4", "--api-provider", provider, "--api-calibrate",
            "--api-strokes", "--no-api-coach"]
    if provider == "custom":
        args.extend(["--api-base-url", "https://example.invalid/v1", "--api-key-env", env, "--api-model", model])
    assert cli.main(args) == 0
    config = analyze.call_args.kwargs["compute_config"]
    assert config.enable_api_calibration and config.enable_api_stroke_refiner and not config.enable_api_coach
    assert (config.api.model, config.api.api_key_env) == (model, env)
    assert cli.main(args + ["--no-api-calibrate", "--no-api-strokes"]) == 0
    config = analyze.call_args.kwargs["compute_config"]
    assert not config.enable_api_calibration and not config.enable_api_stroke_refiner


def test_all_video_labels():
    assert set(video.STROKE_OVERLAYS) == set(TECHNIQUES) - {"unknown", "other"}
    assert video.STROKE_OVERLAYS["forehand_loop"] == "FH LOOP"
    assert video.STROKE_OVERLAYS["backhand_flick"] == "BH FLICK"


def test_report_exports(workspace):
    report = pipeline.demo(workspace)
    report.court.source = "api_vision"
    stroke = report.players[0].strokes[0]
    stroke.technique = "forehand_loop"
    stroke.technique_zh = TECHNIQUES[stroke.technique]
    stroke.technique_evidence = "低位引拍向上摩擦"
    stroke.technique_source = "api_text"
    reporting.export_report(report, workspace)
    data = json.loads((workspace / "report.json").read_text(encoding="utf8"))
    assert data["players"][0]["technique_distribution"]["正手拉弧圈"] >= 1
    for name in ("report.md", "report.html"):
        content = (workspace / name).read_text(encoding="utf8")
        assert all(s in content for s in ("正手拉弧圈", "技术细类分布", "api_text", "api_vision", "低位引拍向上摩擦"))
    with (workspace / "metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["court_source"] == "api_vision" and row["technique_source"] == "api_text"
    assert row["technique_zh"] == "正手拉弧圈"


def test_streamlit_api_preview(workspace, monkeypatch):
    with patch("tempfile.TemporaryDirectory", return_value=SimpleNamespace(name=str(workspace))):
        from streamlit.testing.v1 import AppTest

    script = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.chdir(workspace)
    info = VideoInfo(30, 120, 640, 480)
    scan = VideoScanResult(info, [SceneSegment(1, 0, 120, 0, 4, is_primary=True)],
                           [RallySegment(1, 1, 0, 120, 0, 4)], 30, 1.)
    monkeypatch.setattr(video, "probe_video", Mock(return_value=info))
    monkeypatch.setattr(rally, "scan_video_segments", Mock(return_value=scan))
    image = np.zeros((480, 640, 3), np.uint8)
    anchor = PreviewAnchor(30, 1, image, [1], CourtGeometry(640, 480))
    monkeypatch.setattr(tracker, "preview_players", Mock(return_value=anchor))
    secret = uuid4().hex
    seen = []

    def calibrate(source, span, config, *, scene_id, anchor_frame):
        assert config.api.get_key() == secret and config.api.provider == "openai"
        assert config.enable_api_calibration and config.enable_api_stroke_refiner
        seen.append(anchor_frame)
        court = CourtGeometry(640, 480, source="api_vision", confidence=.94)
        return ApiCalibrationResult(court, PreviewAnchor(anchor_frame, scene_id, image, [1, 2], court))

    monkeypatch.setattr(api_calibration, "calibrate_scene", calibrate)
    app = AppTest.from_file(str(script), default_timeout=15).run()

    def widget(items, title):
        return next(item for item in items if item.label == title)

    widget(app.selectbox, "API 提供商").select("DeepSeek").run()
    assert widget(app.text_input, "API Model").value == "deepseek-chat"
    widget(app.selectbox, "API 提供商").select("OpenAI 通用").run()
    widget(app.text_input, "API Key").set_value(secret).run()
    widget(app.checkbox, "API 关键帧标定球桌与球员").check().run()
    widget(app.checkbox, "API 细粒度技术识别").check().run()
    app.file_uploader[0].set_value(("training.mp4", b"video", "video/mp4")).run()
    widget(app.button, "一键扫描").click().run()
    widget(app.button, "用 API 标定当前帧台桌与球员").click().run()
    assert not app.error and not app.exception
    assert seen == [30] and app.session_state["preview_cache"][1].court.source == "api_vision"
    assert secret not in repr(app.session_state["preview_cache"])
    assert all(secret.encode() not in f.read_bytes() for f in workspace.rglob("*") if f.is_file())
