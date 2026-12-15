import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from mtt import __main__ as cli, pipeline, rally, reporting, tracker, video
from mtt.models import (
    AnalysisReport, CourtGeometry, FrameSpan, PlayerReport, PreviewAnchor, RallySegment,
    SceneSegment, Stroke, StrokeMetrics, VideoInfo, VideoScanResult,
)


@pytest.fixture
def scan_result():
    return VideoScanResult(
        VideoInfo(10.0, 100, 64, 48),
        [SceneSegment(1, 10, 60, 1.0, 6.0, is_primary=True, representative_frame=32),
         SceneSegment(2, 60, 90, 6.0, 9.0, representative_frame=70, identity_ambiguous=True,
                      stats={"strokes": 1})],
        [RallySegment(1, 1, 10, 30, 1.0, 3.0, export_start_sec=0.0, export_end_sec=2.0),
         RallySegment(2, 1, 30, 60, 3.0, 6.0, status="idle", selected=False, reason="<暂停|休息>"),
         RallySegment(3, 2, 60, 90, 6.0, 9.0, export_start_sec=2.0, export_end_sec=5.0)],
        recommended_preview_frame=22,
        recommended_preview_sec=2.2,
        kept_ratio=0.625,
        skipped_idle_sec=3.0,
        warnings=["请核对扫描范围"],
    )


def _report(scan_result):
    strokes = [Stroke(13, 15, 17, scene_id=1, rally_id=1),
               Stroke(62, 65, 68, scene_id=2, rally_id=3)]
    metrics = [StrokeMetrics(), StrokeMetrics()]
    player = PlayerReport(2, 10.0, 50, strokes, metrics, None, [])
    return AnalysisReport(
        "训练.mp4", 10.0, 50, strokes=strokes, metrics=metrics, players=[player],
        clip_summary=dict(start_sec=1.0, end_sec=9.0, kept_ratio=0.625, skipped_idle_sec=3.0,
                          skip_mode="smart", export_mode="compact", scene_mode="all_valid", preset="match"),
        scenes=scan_result.scenes, rallies=scan_result.rallies,
        stage_timings={"scan": 0.75, "export": 2.0}, warnings=scan_result.warnings,
    )


def test_report_exports_v4_timeline(workspace, monkeypatch, scan_result):
    monkeypatch.setattr(reporting, "_write_chart", lambda _report, path: path.touch())
    report = _report(scan_result)
    paths = reporting.export_report(report, workspace)

    html = paths["html"].read_text(encoding="utf-8")
    markdown = paths["markdown"].read_text(encoding="utf-8")
    for document in (html, markdown):
        for label in ("原片分析范围 1.000 → 9.000", "保留 62.5%", "跳过 37.5%", "机位",
                      "回合与导出时间", "原片范围 s", "导出范围 s", "2.000 → 5.000",
                      "导出击球 s", "2.500", "身份待确认", "scan 0.75 秒", "请核对扫描范围"):
            assert label in document
    assert "&lt;暂停|休息&gt;" in html
    assert r"&lt;暂停\|休息&gt;" in markdown
    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert data["clip_summary"]["kept_ratio"] == 0.625
    assert data["clip_summary"]["skipped_ratio"] == 0.375
    assert data["scenes"][1]["identity_ambiguous"]
    assert data["scenes"][1]["stats"] == {"strokes": 1}
    assert data["rallies"][1]["export_start_sec"] is None
    assert data["rallies"][2]["export_start_sec"] == 2.0
    assert data["stage_timings"] == {"scan": 0.75, "export": 2.0}
    assert reporting.export_frame(report, 29) == 19
    assert reporting.export_frame(report, 30) is None
    assert reporting.export_frame(report, 60) == 20
    report.clip_summary["export_mode"] = "full"
    assert reporting.export_frame(report, 30) == 30


def test_cli_scan_default_and_overrides(monkeypatch, capsys, scan_result):
    scan = Mock(return_value=scan_result)
    monkeypatch.setattr(rally, "scan_video_segments", scan)
    assert cli.main(["scan", "training.mp4"]) == 0
    clip = scan.call_args.kwargs["clip_config"]
    assert (clip.skip_mode, clip.export_mode, clip.scene_mode, clip.preset) == (
        "smart", "compact", "all_valid", "doubles_training")

    flags = ["--start", "00:01", "--end", "9", "--preview-time", "00:02.200",
             "--skip-mode", "fast", "--no-auto-skip", "--export-mode", "full",
             "--scene-mode", "primary_only", "--no-detect-scenes", "--preset", "solo_multiball",
             "--rallies", "2, 3"]
    assert cli.main(["scan", "training.mp4", *flags]) == 0
    assert scan.call_args.args == (Path("training.mp4"),)
    clip = scan.call_args.kwargs["clip_config"]
    assert (clip.start_sec, clip.end_sec, clip.preview_sec) == (1, 9, 2.2)
    assert (clip.skip_mode, clip.export_mode, clip.scene_mode, clip.preset) == (
        "off", "full", "primary_only", "solo_multiball")
    assert clip.selected_rallies == (2, 3) and not clip.detect_scene_cuts
    output = capsys.readouterr().out
    assert "推荐预览" in output and "待确认" in output and "<暂停|休息>" in output


@pytest.mark.parametrize(("switches", "skip"), [
    ([], "off"), (["--auto-skip"], "smart"), (["--auto-skip", "--skip-mode", "fast"], "fast"),
])
def test_cli_analyze_skip_modes(monkeypatch, switches, skip):
    analyze = Mock(return_value=AnalysisReport("training.mp4", 10, 80))
    monkeypatch.setattr(cli, "analyze_video", analyze)
    assert cli.main(["analyze", "training.mp4", "--no-track-ball", *switches]) == 0
    assert analyze.call_args.kwargs["clip_config"].skip_mode == skip
    assert not analyze.call_args.kwargs["track_ball"]


@pytest.mark.parametrize("flags", [
    ["--start", "之"], ["--start", "3", "--end", "2"], ["--rallies", "2,2"], ["--rallies", "0"],
])
def test_cli_rejects_invalid_clip_selection(monkeypatch, flags):
    analyze = Mock()
    monkeypatch.setattr(cli, "analyze_video", analyze)
    with pytest.raises(SystemExit) as error:
        cli.main(["analyze", "training.mp4", *flags])
    assert error.value.code == 1
    analyze.assert_not_called()


def test_streamlit_v4_upload_scan_override_preview_and_review(workspace, monkeypatch, scan_result):
    with patch("tempfile.TemporaryDirectory", return_value=SimpleNamespace(name=str(workspace))):
        from streamlit.testing.v1 import AppTest

    script = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.chdir(workspace)
    probe = Mock(return_value=scan_result.video)
    scan = Mock(return_value=scan_result)
    preview_calls = []

    def preview(path, *, frame_index, scene_id, frame_span, config, table):
        assert path.read_bytes() == b"video"
        assert frame_index in frame_span
        preview_calls.append((frame_index, scene_id, frame_span, config, table))
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        return PreviewAnchor(frame_index, scene_id, image, [1, 2], CourtGeometry(64, 48))

    result = _report(scan_result)
    analyze = Mock(return_value=result)
    monkeypatch.setattr(video, "probe_video", probe)
    monkeypatch.setattr(rally, "scan_video_segments", scan)
    monkeypatch.setattr(tracker, "preview_players", preview)
    monkeypatch.setattr(pipeline, "analyze_video", analyze)
    app = AppTest.from_file(str(script)).run()

    def widget(items, prefix):
        return next(item for item in items if item.label.startswith(prefix))

    app.file_uploader[0].set_value(("training.mp4", b"video", "video/mp4")).run()
    probe.assert_called_once()
    scan.assert_not_called()
    widget(app.text_input, "起点 MM:SS").set_value("00:01").run()
    widget(app.text_input, "终点 MM:SS").set_value("00:09").run()
    assert widget(app.slider, "起止范围").value == (10, 90)
    widget(app.button, "一键扫描").click().run()
    assert not app.exception and not app.error
    assert preview_calls[-1][:3] == (22, 1, FrameSpan(10, 60))
    scan.assert_called_once()
    clip = scan.call_args.kwargs["clip_config"]
    assert (clip.start_sec, clip.end_sec, clip.skip_mode) == (1.0, 9.0, "smart")
    assert len(app.dataframe) == 2
    assert app.get("vega_lite_chart")

    widget(app.checkbox, "恢复回合 2").check().run()
    widget(app.checkbox, "保留回合 1").uncheck().run()
    widget(app.checkbox, "保留回合 3").uncheck().run()
    widget(app.checkbox, "仅主机位").check().run()
    assert widget(app.checkbox, "保留回合 3").disabled
    widget(app.selectbox, "导出模式").select("full").run()

    widget(app.slider, "预览时间轴").set_value(25).run()
    assert preview_calls[-1][0] == 25
    widget(app.button, "+1 帧").click().run()
    assert preview_calls[-1][0] == 26
    widget(app.button, "+1 秒").click().run()
    assert preview_calls[-1][0] == 36
    widget(app.button, "−1 秒").click().run()
    widget(app.button, "−1 帧").click().run()
    assert preview_calls[-1][0] == 25
    widget(app.text_input, "跳转原片时间").set_value("00:06.100").run()
    assert preview_calls[-1][:3] == (61, 2, FrameSpan(60, 90))
    widget(app.selectbox, "预览机位").select(1).run()
    assert preview_calls[-1][0] == 32
    widget(app.text_input, "台面范围").set_value("3,4,30,31").run()
    assert preview_calls[-1][3].court_roi == (3, 4, 30, 31)

    app.multiselect[0].select("2").run()
    widget(app.button, "开始分析").click().run()
    assert not app.error and not app.exception
    kwargs = analyze.call_args.kwargs
    clip = kwargs["clip_config"]
    assert clip.selected_rallies == (2,)
    assert clip.scene_mode == "primary_only" and clip.export_mode == "full"
    assert clip.preview_sec == 3.2 and kwargs["preview_anchor"].frame_index == 32
    assert kwargs["compute_config"].preview_ids == (2,)
    assert kwargs["scan_result"] is scan_result
    assert [r.selected for r in scan_result.rallies] == [True, False, True]
    assert scan_result.rallies[1].export_start_sec is None

    assert widget(app.selectbox, "查看球员").value == "2 号球员"
    widget(app.selectbox, "复盘机位").select(2).run()
    widget(app.selectbox, "复盘回合").select(3).run()
    assert widget(app.selectbox, "逐拍复盘").options == ["第 2 拍 · 其他"]
    assert any("导出击球 2.500" in item.value for item in app.caption)

    widget(app.checkbox, "仅主机位").uncheck().run()
    assert not widget(app.checkbox, "保留回合 3").value
    widget(app.checkbox, "恢复回合 2").uncheck().run()
    widget(app.button, "一键扫描").click().run()
    widget(app.button, "开始分析").click().run()
    assert analyze.call_args.kwargs["clip_config"].selected_rallies == ()
    scan.assert_called_once()
    probe.assert_called_once()
    assert list(Path("out").rglob("training.mp4")) == [analyze.call_args.args[0]]
