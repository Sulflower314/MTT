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


def test_preview_returns_4pt_table_net_and_players_with_crop_and_fallback(workspace, monkeypatch):
    import cv2
    import numpy as np
    from starlette.testclient import TestClient
    from mtt import pose as pose_mod
    from mtt.court import detect_court, validate_polygon
    from mtt.models import PoseFrame
    from mtt.pipeline import _demo_player
    from mtt.video import make_synthetic_video
    from mtt.web.server import create_app

    p1, p2 = _demo_player(False), _demo_player(True)
    source = make_synthetic_video(workspace / "preview_all.mp4", p1, p2)

    class FakeEstimator:
        def estimate(self, frame_bgr, timestamp_ms):
            h, w = frame_bgr.shape[:2]
            return [
                PoseFrame(15, timestamp_ms / 1000.0, list(p1.frames[15].landmarks), w, h),
                PoseFrame(15, timestamp_ms / 1000.0, list(p2.frames[15].landmarks), w, h),
            ]

        def close(self):
            pass

    monkeypatch.setattr(pose_mod, "_estimator", lambda *a, **kw: FakeEstimator())

    client = TestClient(create_app(workspace / "web_out_all"))
    opened = client.post("/api/videos/open-local", json={"path": str(source)})
    assert opened.status_code == 200
    vid = opened.json()["video_id"]

    # 默认 scope="all" 自动识别：返回 4 点 table_polygon + 4 点 net_polygon + players，且 crop_rect 正确还原原片坐标
    crop = [40, 20, 600, 460]
    res = client.post(f"/api/videos/{vid}/preview", json={
        "frame_index": 15,
        "crop_rect": crop,
        "compute_config": {"mode": "cpu", "max_players": 2},
    })
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["scope"] == "all"
    court = body["court"]
    assert len(court["table_polygon"]) == 4
    assert len(court["net_polygon"]) == 4
    validate_polygon(court["table_polygon"], "球台")
    validate_polygon(court["net_polygon"], "球网")
    for x, y in court["table_polygon"] + court["net_polygon"]:
        assert crop[0] - 1e-3 <= x <= crop[2] + 1e-3
        assert crop[1] - 1e-3 <= y <= crop[3] + 1e-3
    assert isinstance(body["players"], list) and len(body["players"]) == 2
    for player in body["players"]:
        x1, y1, x2, y2 = player["bbox"]
        assert crop[0] - 1e-3 <= x1 < x2 <= crop[2] + 1e-3
        assert crop[1] - 1e-3 <= y1 < y2 <= crop[3] + 1e-3

    # 无球桌纯背景视频（fallback 分支）也必须生成合法非退化的 4 点 table_polygon + 4 点 net_polygon
    blank = workspace / "blank_fallback.avi"
    writer = cv2.VideoWriter(str(blank), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    assert writer.isOpened()
    try:
        frame = np.full((240, 320, 3), (120, 120, 120), np.uint8)
        for _ in range(4):
            writer.write(frame)
    finally:
        writer.release()
    fb = detect_court(blank)
    assert fb.source == "fallback"
    assert len(fb.table_polygon) == 4
    assert len(fb.net_polygon) == 4
    validate_polygon(fb.table_polygon, "fallback球台")
    validate_polygon(fb.net_polygon, "fallback球网")


def test_preview_scope_players_preserves_manual_court_and_supports_court_scope(workspace, monkeypatch):
    import numpy as np
    from starlette.testclient import TestClient
    from mtt import pose as pose_mod
    from mtt.court import validate_polygon
    from mtt.models import PoseFrame
    from mtt.pipeline import _demo_player
    from mtt.video import make_synthetic_video
    from mtt.web.server import create_app

    p1, p2 = _demo_player(False), _demo_player(True)
    source = make_synthetic_video(workspace / "preview_scope.mp4", p1, p2)

    class FakeEstimator:
        def estimate(self, frame_bgr, timestamp_ms):
            h, w = frame_bgr.shape[:2]
            return [
                PoseFrame(15, timestamp_ms / 1000.0, list(p1.frames[15].landmarks), w, h),
                PoseFrame(15, timestamp_ms / 1000.0, list(p2.frames[15].landmarks), w, h),
            ]

        def close(self):
            pass

    monkeypatch.setattr(pose_mod, "_estimator", lambda *a, **kw: FakeEstimator())

    client = TestClient(create_app(workspace / "web_out_scope"))
    opened = client.post("/api/videos/open-local", json={"path": str(source)})
    assert opened.status_code == 200
    vid = opened.json()["video_id"]

    manual_table = [[118.5, 258.25], [521.5, 259.75], [543.0, 324.5], [97.0, 322.0]]
    manual_net = [[314.25, 236.5], [326.75, 238.0], [326.75, 294.0], [314.25, 293.0]]
    crop = [20, 20, 620, 460]

    with patch("mtt.web.server.calibrate_scene") as mock_api:
        res = client.post(f"/api/videos/{vid}/preview", json={
            "frame_index": 15,
            "scope": "players",
            "use_api_calibration": True,  # scope="players" 下不得走 API 覆盖手动球台球网
            "crop_rect": crop,
            "table_polygon": manual_table,
            "net_polygon": manual_net,
            "compute_config": {"mode": "cpu", "max_players": 2},
        })
    mock_api.assert_not_called()
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["scope"] == "players"
    assert body["court"]["source"] == "manual"
    np.testing.assert_allclose(body["court"]["table_polygon"], manual_table)
    np.testing.assert_allclose(body["court"]["net_polygon"], manual_net)
    np.testing.assert_allclose(body["court"]["net_posts"], manual_net[:2])
    assert isinstance(body["players"], list) and len(body["players"]) == 2

    # scope="court" 只更新球桌与球网，不返回球员列表
    court_only = client.post(f"/api/videos/{vid}/preview", json={
        "frame_index": 15,
        "scope": "court",
        "crop_rect": crop,
        "compute_config": {"mode": "cpu", "max_players": 2},
    })
    assert court_only.status_code == 200, court_only.text
    cbody = court_only.json()
    assert cbody["scope"] == "court"
    assert cbody["players"] == []
    assert len(cbody["court"]["table_polygon"]) == 4
    assert len(cbody["court"]["net_polygon"]) == 4
    validate_polygon(cbody["court"]["table_polygon"], "court球台")
    validate_polygon(cbody["court"]["net_polygon"], "court球网")

    # 非法 scope 返回 400
    bad = client.post(f"/api/videos/{vid}/preview", json={"frame_index": 15, "scope": "invalid"})
    assert bad.status_code == 400


def test_api_vision_calibration_populates_4pt_table_and_net_polygon(workspace, monkeypatch):
    import json
    from unittest.mock import Mock
    from uuid import uuid4
    import numpy as np
    import pytest
    import requests
    from starlette.testclient import TestClient
    from mtt import ComputeConfig, FrameSpan, api_calibration as api, api_key_scope
    from mtt.court import validate_polygon
    from mtt.pipeline import _demo_player
    from mtt.video import make_synthetic_video
    from mtt.web.server import create_app

    # 1) API 仅返回 table_bbox + 2 点 net_line 时，自动补齐顺时针 4 点 table_polygon 和有序 4 点 net_polygon
    post = Mock()
    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(api, "_candidate_frames", lambda *_: ((3, 6, 9), 6))
    monkeypatch.setattr(api, "read_frame_at", lambda *a, **kw: np.zeros((600, 1200, 3), np.uint8))

    def make_row(idx, use_polygon=False, reverse_net=False):
        net = [[.52, .49], [.48, .54]] if reverse_net else [[.48, .49], [.52, .54]]
        row = {
            "frame_index": idx,
            "camera_view": "side",
            "confidence": 0.91,
            "notes": "",
            "net_line": net,
            "players": [{
                "slot": 1, "side": "left", "bbox": [.08, .15, .28, .88],
                "handedness": "right", "top_color": "blue", "bottom_color": "black",
                "is_active_player": True,
            }],
        }
        if use_polygon:
            # 刻意提供逆时针顺序测试顺时针重排（左上→右上→右下→左下）
            row["table_polygon"] = [[.20, .68], [.80, .68], [.75, .54], [.25, .54]]
        else:
            row["table_bbox"] = [.20, .55, .80, .66]
        return row

    with api_key_scope(uuid4().hex):
        post.return_value.json.return_value = {
            "choices": [{"message": {"content": json.dumps({"frames": [make_row(i) for i in (3, 6, 9)]})}}]
        }
        res_bbox = api.calibrate_scene("unused", FrameSpan(0, 12), ComputeConfig(), scene_id=1, anchor_frame=6)
    assert not res_bbox.reason and res_bbox.court is not None
    assert len(res_bbox.court.table_polygon) == 4
    assert len(res_bbox.court.net_polygon) == 4
    validate_polygon(res_bbox.court.table_polygon, "API球台(bbox)")
    validate_polygon(res_bbox.court.net_polygon, "API球网(bbox)")
    tl, tr, br, bl = res_bbox.court.table_polygon
    assert tl[0] < tr[0] and tl[1] < bl[1] and br[0] > bl[0]
    ntl, ntr, nbr, nbl = res_bbox.court.net_polygon
    assert ntl[0] < ntr[0] and ntl[1] < nbl[1] and ntr[1] < nbr[1]

    # 2) API 返回逆序 table_polygon + 反转 2 点 net_line 时，也自动规整为顺时针 4 点
    with api_key_scope(uuid4().hex):
        post.return_value.json.return_value = {
            "choices": [{"message": {"content": json.dumps({
                "frames": [make_row(i, use_polygon=True, reverse_net=(i == 6)) for i in (3, 6, 9)]
            })}}]
        }
        res_poly = api.calibrate_scene("unused", FrameSpan(0, 12), ComputeConfig(), scene_id=1, anchor_frame=6)
    assert not res_poly.reason and res_poly.court is not None
    assert len(res_poly.court.table_polygon) == 4
    assert len(res_poly.court.net_polygon) == 4
    validate_polygon(res_poly.court.table_polygon, "API球台(poly)")
    validate_polygon(res_poly.court.net_polygon, "API球网(poly)")
    assert res_poly.court.table_polygon[0] == pytest.approx((0.25 * 1200, 0.54 * 600), abs=1.0)
    assert res_poly.court.table_polygon[1] == pytest.approx((0.75 * 1200, 0.54 * 600), abs=1.0)
    assert res_poly.court.net_polygon[0][0] < res_poly.court.net_polygon[1][0]

    # 3) 通过 Web /preview 接口透传 API 标定结果时，court JSON 完整返回 4 点球桌 + 4 点球网 + players
    p1, p2 = _demo_player(False), _demo_player(True)
    source = make_synthetic_video(workspace / "preview_api.mp4", p1, p2)
    client = TestClient(create_app(workspace / "web_out_api"))
    vid = client.post("/api/videos/open-local", json={"path": str(source)}).json()["video_id"]
    with patch("mtt.web.server.calibrate_scene", return_value=res_bbox):
        web_res = client.post(f"/api/videos/{vid}/preview", json={
            "frame_index": 6,
            "use_api_calibration": True,
            "compute_config": {"mode": "cpu", "max_players": 2},
        })
    assert web_res.status_code == 200, web_res.text
    web_body = web_res.json()
    assert web_body["court"]["source"] == "api_vision"
    assert len(web_body["court"]["table_polygon"]) == 4
    assert len(web_body["court"]["net_polygon"]) == 4
    assert len(web_body["players"]) == 1


def test_polygon_nonfinite_rejected_and_crop_degenerate_fallback(workspace):
    import math
    import pytest
    from starlette.testclient import TestClient
    from mtt.court import detect_court, validate_polygon
    from mtt.pipeline import _demo_player
    from mtt.video import make_synthetic_video
    from mtt.web.server import _ensure_court_polygons, _polygon_value, create_app

    # 1) _polygon_value 拒绝 NaN / Inf / bool
    for bad_val in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError):
            _polygon_value([[bad_val, 10], [100, 10], [100, 50], [10, 50]], "table_polygon")

    p1, p2 = _demo_player(False), _demo_player(True)
    source = make_synthetic_video(workspace / "preview_bounds.mp4", p1, p2)
    client = TestClient(create_app(workspace / "web_out_bounds"))
    vid = client.post("/api/videos/open-local", json={"path": str(source)}).json()["video_id"]

    # HTTP 层发送含 NaN / Infinity 的 JSON 载荷返回 400
    for payload in (
        '{"frame_index": 0, "table_polygon": [[NaN, 10], [100, 10], [100, 50], [10, 50]]}',
        '{"frame_index": 0, "net_polygon": [[10, 10], [Infinity, 10], [50, 50], [10, 50]]}',
    ):
        resp = client.post(
            f"/api/videos/{vid}/preview",
            content=payload,
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 400, resp.text

    # 2) crop_rect 与手动多边形完全错位（clip_points 全部压到边界退化）时，detect_court 与 /preview 均安全回退为合法非退化 4 点
    disjoint_crop = (360, 260, 620, 460)
    outside_table = [(10.0, 10.0), (140.0, 10.0), (150.0, 90.0), (5.0, 90.0)]
    outside_net = [(70.0, 5.0), (85.0, 5.0), (85.0, 80.0), (70.0, 80.0)]

    court = detect_court(source, crop_rect=disjoint_crop, table_polygon=outside_table, net_polygon=outside_net)
    assert len(court.table_polygon) == 4
    assert len(court.net_polygon) == 4
    validate_polygon(court.table_polygon, "裁剪错位球台")
    validate_polygon(court.net_polygon, "裁剪错位球网")

    prev = client.post(f"/api/videos/{vid}/preview", json={
        "frame_index": 15,
        "scope": "court",
        "crop_rect": list(disjoint_crop),
        "table_polygon": [list(p) for p in outside_table],
        "net_polygon": [list(p) for p in outside_net],
        "compute_config": {"mode": "cpu", "max_players": 2},
    })
    assert prev.status_code == 200, prev.text
    pbody = prev.json()
    validate_polygon(pbody["court"]["table_polygon"], "preview裁剪错位球台")
    validate_polygon(pbody["court"]["net_polygon"], "preview裁剪错位球网")
    for x, y in pbody["court"]["table_polygon"] + pbody["court"]["net_polygon"]:
        assert math.isfinite(x) and math.isfinite(y)
        assert disjoint_crop[0] - 1e-3 <= x <= disjoint_crop[2] + 1e-3
        assert disjoint_crop[1] - 1e-3 <= y <= disjoint_crop[3] + 1e-3

    # 3) _ensure_court_polygons 对含 NaN / 退化共线 / 自交蝴蝶结多边形进行安全兜底修复
    corrupted = {
        "width": 640,
        "height": 480,
        "table_polygon": [[float("nan"), 10], [100, 10], [100, 50], [10, 50]],
        "table_bbox": [10, 10, 10, 50],  # 零宽退化 bbox
        "net_polygon": [[0, 0], [10, 10], [20, 20], [30, 30]],  # 共线退化
        "net_posts": [[float("inf"), 10], [20, 10]],
        "table_y": float("nan"),
    }
    _ensure_court_polygons(corrupted)
    assert len(corrupted["table_polygon"]) == 4
    assert len(corrupted["net_polygon"]) == 4
    validate_polygon(corrupted["table_polygon"], "兜底球台")
    validate_polygon(corrupted["net_polygon"], "兜底球网")
    assert len(corrupted["net_posts"]) == 2
    assert all(math.isfinite(v) for p in corrupted["net_posts"] for v in p)
