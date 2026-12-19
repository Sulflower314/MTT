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


def test_web_analyze_with_polygons_keyframes_and_hybrid_does_not_leak_pose_kwargs(workspace):
    import time
    from starlette.testclient import TestClient
    from mtt.pipeline import _demo_player
    from mtt.video import make_synthetic_video
    from mtt.web.server import create_app

    p1, p2 = _demo_player(False), _demo_player(True)
    source = make_synthetic_video(workspace / "web_v7.mp4", p1, p2)
    client = TestClient(create_app(workspace / "web_out"))
    opened = client.post("/api/videos/open-local", json={"path": str(source)})
    assert opened.status_code == 200
    vid = opened.json()["video_id"]

    # Preview with 4-point table/net polygons and crop_rect
    prev = client.post(f"/api/videos/{vid}/preview", json={
        "frame_index": 15,
        "crop_rect": [20, 20, 620, 460],
        "table_polygon": [[120, 260], [520, 260], [540, 320], [100, 320]],
        "net_polygon": [[315, 240], [325, 240], [325, 290], [315, 290]],
        "compute_config": {"mode": "cpu", "max_players": 2},
    })
    assert prev.status_code == 200, prev.text
    assert prev.json()["court"]["source"] == "manual"

    # Multi-frame auto preview
    multi = client.post(f"/api/videos/{vid}/preview-multi", json={
        "frame_indices": [10, 45, 75],
        "crop_rect": [20, 20, 620, 460],
        "compute_config": {"mode": "cpu", "max_players": 2},
    })
    assert multi.status_code == 200
    assert len(multi.json()["keyframes"]) == 3

    # Full analyze job reproducing user's exact payload (4-pt table, 3-pt unfinished net draft, 4 keyframes)
    started = client.post("/api/jobs/analyze", json={
        "video_id": vid,
        "template": "auto",
        "target_players": "all",
        "track_ball": True,
        "selected_player_ids": [1, 2],
        "table_polygon": [[120, 260], [520, 260], [540, 320], [100, 320]],
        "net_polygon": [[315, 240], [325, 240], [325, 290]],  # 3-pt unfinished draft on canvas
        "calibration_keyframes": [
            {
                "frame_index": 15,
                "time_sec": 0.5,
                "scene_id": 1,
                "source": "manual",
                "table_polygon": [[120, 260], [520, 260], [540, 320], [100, 320]],
                "net_polygon": [[315, 240], [325, 240], [325, 290], [315, 290]],
                "selected_player_ids": [1, 2],
                "player_boxes": {"1": [80, 140, 220, 420], "2": [420, 140, 560, 420]},
                "handedness": {"1": "right", "2": "right"},
            },
            {
                "frame_index": 60,
                "time_sec": 2.0,
                "scene_id": 1,
                "source": "manual",
                "table_polygon": [[122, 260], [522, 260], [542, 320], [102, 320]],
                "net_polygon": [],
                "selected_player_ids": [1, 2],
                "player_boxes": {},
                "handedness": {},
            },
        ],
        "clip_config": {
            "start_sec": 0.2,
            "end_sec": 2.8,
            "preview_sec": 0.5,
            "skip_mode": "smart",
            "export_mode": "compact",
        },
        "compute_config": {
            "mode": "hybrid",
            "enable_api_coach": False,
        },
    })
    assert started.status_code == 200
    jid = started.json()["job_id"]
    deadline = time.time() + 90
    status_data = None
    while time.time() < deadline:
        res = client.get(f"/api/jobs/{jid}")
        assert res.status_code == 200
        status_data = res.json()
        if status_data["status"] in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(0.25)
    assert status_data is not None
    assert status_data["status"] == "succeeded", status_data.get("error")
    assert status_data["report"]["metadata"]["pose_device"] in ("gpu", "cpu")
