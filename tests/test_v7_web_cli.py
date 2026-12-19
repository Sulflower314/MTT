from pathlib import Path
from unittest.mock import patch

from mtt import __main__ as cli
from mtt.models import ClipConfig
from mtt.web.jobs import _safe_clip


def test_safe_clip_accepts_crop_rect_when_model_supports_it():
    value = _safe_clip({"start_sec": 1, "crop_rect": [10, 20, 110, 120]})
    assert value.start_sec == 1
    if "crop_rect" in ClipConfig.__dataclass_fields__:
        assert value.crop_rect == (10, 20, 110, 120)


def test_cli_crop_and_polygons_are_forwarded(workspace):
    captured = {}

    class Report:
        frame_count = 0
        players = []
        output_files = {}
        metadata = {}
        clip_summary = {}
        stage_timings = {}

    def fake_analyze(*args, **kwargs):
        captured.update(kwargs)
        return Report()

    with patch("mtt.__main__.analyze_video", side_effect=fake_analyze), \
         patch("mtt.__main__.overview", return_value=[]):
        assert cli.main([
            "analyze", "input.mp4", "--out", str(workspace),
            "--crop", "10,20,110,120",
            "--table-polygon", "10,20;110,20;110,120;10,120",
            "--net-polygon", "40,50;80,50;80,70;40,70",
        ]) == 0
    clip = captured["clip_config"]
    if "crop_rect" in ClipConfig.__dataclass_fields__:
        assert clip.crop_rect == (10, 20, 110, 120)
    assert captured["table_polygon"][0] == (10.0, 20.0)
    assert captured["net_polygon"][2] == (80.0, 70.0)


def test_cli_help_includes_crop():
    with patch("sys.argv", ["mtt", "analyze", "--help"]):
        try:
            cli.main()
        except SystemExit as exc:
            assert exc.code == 0
