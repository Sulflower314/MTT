import json
from enum import Enum
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from starlette.testclient import TestClient

from mtt import api_stroke_classifier, coach_api, pose as pose_mod
from mtt.ball import TableConfig, _court_calibration, analyze_track
from mtt.court import detect_court
from mtt.models import (
    AnalysisReport,
    BallDiagnostics,
    BallPoint,
    BallTrack,
    CalibrationKeyframe,
    ClipConfig,
    ComputeConfig,
    CourtGeometry,
    PlayerReport,
    PoseFrame,
    PoseSequence,
    PreviewAnchor,
    SceneSegment,
    Stroke,
    StrokeMetrics,
)
from mtt.pipeline import (
    _apply_crop_to_player_anchor_data,
    _demo_player,
    _synthetic_sequence,
    analyze_video,
    apply_crop_to_anchor,
    apply_crop_to_court,
)
from mtt.reporting import _json_value, build_analysis_report, export_report
from mtt.video import make_synthetic_video
from mtt.web.jobs import Job, JobManager, _json_safe
from mtt.web.server import create_app


def test_ball_calibration_and_track_outputs_native_python_scalars():
    table = TableConfig(
        net_x=np.float32(160.0),
        net_top_y=np.float32(110.0),
        table_y=np.float32(130.0),
        length_px=np.float32(200.0),
    )
    resolved = table.resolve(320, 240)
    for key in ("net_x", "net_top_y", "table_y", "length_px"):
        assert type(resolved[key]) is float
    assert type(resolved["estimated"]) is bool

    court = CourtGeometry(
        320,
        240,
        table_polygon=((60.0, 120.0), (260.0, 120.0), (270.0, 150.0), (50.0, 150.0)),
        net_polygon=((155.0, 108.0), (165.0, 108.0), (165.0, 135.0), (155.0, 135.0)),
        source="manual",
        confidence=0.95,
    )
    cal = _court_calibration(None, court, 320, 240, None)
    for key in ("net_x", "net_top_y", "table_y", "length_px"):
        assert type(cal[key]) is float
    assert type(cal["estimated"]) is bool

    pts = [
        BallPoint(0, float(np.float32(120.0)), float(np.float32(95.0))),
        BallPoint(1, float(np.float32(150.0)), float(np.float32(98.0))),
        BallPoint(2, float(np.float32(175.0)), float(np.float32(134.0))),
        BallPoint(3, float(np.float32(205.0)), float(np.float32(105.0))),
    ]
    track = analyze_track(pts, 30.0, 240, cal)
    assert type(track.speed_px_s) is float
    assert type(track.speed_m_s) is float
    assert track.crossings
    for event in track.crossings:
        assert type(event["frame"]) is int
        assert type(event["height_normalized"]) is float
        assert type(event["height_cm"]) is float


def test_export_report_and_jobs_serialize_numpy_and_non_finite_values(workspace):
    seq = _synthetic_sequence(30)
    stroke = Stroke(
        start_frame=2,
        impact_frame=10,
        end_frame=18,
        phases={"backswing": (2, 9), "impact": (9, 11), "follow_through": (11, 18)},
        label="forehand",
        technique="forehand_drive",
        technique_confidence=np.float32(0.85),
        technique_features={
            "arr": np.array([1.0, np.nan, 3.5], dtype=np.float32),
            "flag": np.bool_(True),
            "count": np.int64(4),
        },
    )
    metric = StrokeMetrics(
        stroke_index=0,
        label="forehand",
        elbow_angle_start=np.float32(115.2),
        elbow_angle_impact=np.float32(98.4),
        wrist_peak_speed=np.float32(2.45),
        feature_series={"wrist_speed": [np.float32(1.0), np.float32(np.nan), np.float64(np.inf)]},
    )
    ball = BallTrack(
        points=[BallPoint(0, 100.0, 120.0)],
        crossings=[{"frame": np.int64(5), "height_cm": np.float32(12.5), "height_normalized": np.float32(0.05)}],
        speed_px_s=np.float32(420.0),
        speed_m_s=np.float32(5.8),
        calibration={
            "net_x": np.float32(320.0),
            "net_top_y": np.float32(240.0),
            "table_y": np.float32(280.0),
            "length_px": np.float32(400.0),
            "estimated": np.bool_(False),
            "source": "manual",
        },
        diagnostics=BallDiagnostics(total_frames=30, detected_frames=12),
    )
    scene = SceneSegment(
        scene_id=1,
        start_frame=0,
        end_frame=30,
        start_sec=0.0,
        end_sec=1.0,
        is_primary=True,
        has_table=True,
        table_confidence=0.95,
        stats={
            "calibration": dict(ball.calibration),
            "nan_stat": np.float32(np.nan),
            "inf_stat": float("inf"),
            "arr_stat": np.array([np.int64(1), np.int64(2)]),
            "flag": np.bool_(False),
        },
    )
    player = PlayerReport(
        player_id=1,
        fps=30.0,
        frame_count=30,
        strokes=[stroke],
        metrics=[metric],
        comparison=None,
        comparisons=[None],
        metadata={"pose_frames": np.int64(30), "clothing_locked": np.bool_(True)},
    )
    class SampleEnum(Enum):
        FOREHAND = "forehand_drive"
        SCORE = np.float32(0.95)

    report = build_analysis_report(
        workspace / "dummy.mp4",
        seq,
        strokes=[stroke],
        metrics=[metric],
        metadata={
            "pose_device": "cpu",
            "compute_mode": "cpu",
            "backend": "mediapipe",
            "ball_device": "cpu",
            "extra_array": np.array([[1, 2], [3, 4]], dtype=np.int32),
            "zero_dim_float": np.array(np.float32(1.5)),
            "zero_dim_nan": np.array(np.nan),
            "complex_val": np.complex64(1.25 + 2.5j),
            "complex_nan": np.complex64(complex(np.nan, 1.0)),
            "raw_bytes": b"hello-mtt",
            "byte_buf": bytearray(b"buffer-ok"),
            "enum_name": SampleEnum.FOREHAND,
            "enum_score": SampleEnum.SCORE,
            "non_finite": np.float32(np.nan),
        },
    )
    report.players = [player]
    report.ball = ball
    report.scenes = [scene]
    report.clip_summary = {"kept_ratio": np.float32(0.75), "skipped_idle_sec": np.float32(0.25)}

    # Also verify dataclass class itself does not break _json_value / _json_safe
    assert _json_value(AnalysisReport) is AnalysisReport
    assert _json_safe(AnalysisReport) is AnalysisReport

    out_dir = workspace / "report_out"
    files = export_report(report, out_dir)
    for key in ("json", "markdown", "html", "csv", "chart"):
        assert Path(files[key]).is_file()

    parsed = json.loads(Path(files["json"]).read_text(encoding="utf-8"))
    assert parsed["metadata"]["non_finite"] is None
    assert parsed["metadata"]["extra_array"] == [[1, 2], [3, 4]]
    assert parsed["metadata"]["zero_dim_float"] == pytest.approx(1.5)
    assert type(parsed["metadata"]["zero_dim_float"]) is float
    assert parsed["metadata"]["zero_dim_nan"] is None
    assert parsed["metadata"]["complex_val"] == "(1.25+2.5j)"
    assert parsed["metadata"]["complex_nan"] is None
    assert parsed["metadata"]["raw_bytes"] == "hello-mtt"
    assert parsed["metadata"]["byte_buf"] == "buffer-ok"
    assert parsed["metadata"]["enum_name"] == "forehand_drive"
    assert parsed["metadata"]["enum_score"] == pytest.approx(0.95)
    assert parsed["scenes"][0]["stats"]["nan_stat"] is None
    assert parsed["scenes"][0]["stats"]["inf_stat"] is None
    assert parsed["scenes"][0]["stats"]["flag"] is False
    assert type(parsed["clip_summary"]["skipped_ratio"]) is float

    # Verify coach_api and api_stroke_classifier JSON prompts handle numpy/NaN cleanly
    prompt_json = coach_api.build_prompt(player, ball)
    assert json.loads(prompt_json)["player_id"] == 1
    msgs = api_stroke_classifier._messages([(1, 1, stroke)], {})
    assert json.loads(msgs[1]["content"])["strokes"][0]["features"]["arr"] == [1.0, None, 3.5]

    # Verify JobManager.as_dict and Web /api/jobs/{id} serialize safely with allow_nan=False
    manager = JobManager(workspace / "jobs_out")
    job = Job("j_numpy_test", "analyze", status="succeeded")
    job.progress.update(fps=np.float32(np.nan), eta_sec=np.float64(np.inf), current=np.int64(30))
    job.report = report
    job.output_dir = str(out_dir)
    job_dict = manager.as_dict(job)
    dumped = json.dumps(job_dict, ensure_ascii=False, allow_nan=False)
    loaded_job = json.loads(dumped)
    assert loaded_job["progress"]["fps"] is None
    assert loaded_job["progress"]["eta_sec"] is None
    assert loaded_job["progress"]["current"] == 30
    assert loaded_job["report"]["metadata"]["zero_dim_float"] == pytest.approx(1.5)
    assert loaded_job["report"]["metadata"]["zero_dim_nan"] is None
    assert loaded_job["report"]["metadata"]["complex_val"] == "(1.25+2.5j)"
    assert loaded_job["report"]["metadata"]["complex_nan"] is None
    assert loaded_job["report"]["metadata"]["raw_bytes"] == "hello-mtt"
    assert loaded_job["report"]["metadata"]["enum_name"] == "forehand_drive"
    assert "api_key" not in dumped.lower()

    app = create_app(workspace / "server_jobs")
    client = TestClient(app)
    # Verify graceful error fallback if as_dict raises unexpectedly
    service_route = next(r for r in app.routes if getattr(r, "path", "") == "/api/jobs/{job_id}")
    web_service = service_route.endpoint.__self__
    web_service.jobs._jobs[job.job_id] = job
    res = client.get(f"/api/jobs/{job.job_id}")
    assert res.status_code == 200
    assert res.json()["status"] == "succeeded"

    with patch.object(web_service.jobs, "as_dict", side_effect=TypeError("boom float32")):
        res_err = client.get(f"/api/jobs/{job.job_id}")
        assert res_err.status_code == 200
        body_err = res_err.json()
        assert body_err["status"] == "failed"
        assert "boom float32" in body_err["error"]


def test_crop_anchor_and_court_idempotence_and_table_translation(workspace):
    court = CourtGeometry(
        640,
        480,
        table_polygon=((120.0, 260.0), (520.0, 260.0), (540.0, 320.0), (100.0, 320.0)),
        net_polygon=((315.0, 240.0), (325.0, 240.0), (325.0, 290.0), (315.0, 290.0)),
        table_bbox=(100.0, 260.0, 540.0, 320.0),
        table_y=290.0,
        net_x=320.0,
        net_top_y=240.0,
        source="manual",
        confidence=0.95,
    )
    crop = (60, 40, 580, 440)  # 520 x 400
    cropped_once = apply_crop_to_court(court, crop)
    cropped_twice = apply_crop_to_court(cropped_once, crop)
    assert cropped_once.width == 520 and cropped_once.height == 400
    assert cropped_twice is cropped_once
    assert cropped_twice.net_x == pytest.approx(260.0)
    assert cropped_twice.table_y == pytest.approx(250.0)

    image = np.zeros((480, 640, 3), dtype=np.uint8)
    anchor = PreviewAnchor(
        frame_index=10,
        scene_id=1,
        image=image,
        ids=[1, 2],
        court=court,
        boxes={1: (100.0, 140.0, 220.0, 420.0), 2: (590.0, 140.0, 635.0, 420.0)},
        centers={1: (160.0, 280.0), 2: (612.5, 280.0)},
        handedness={1: "left", 2: "right"},
    )
    memo = {}
    a1 = apply_crop_to_anchor(anchor, crop, _memo=memo)
    a2 = apply_crop_to_anchor(anchor, crop, _memo=memo)
    a3 = apply_crop_to_anchor(a1, crop)
    assert a1 is a2
    assert a3 is a1
    assert a1.ids == [1]  # player 2 outside crop_rect is dropped
    assert a1.centers[1] == pytest.approx((100.0, 240.0))
    assert a1.boxes[1] == pytest.approx((40.0, 100.0, 160.0, 380.0))
    assert a1.image.shape == (400, 520, 3)

    # Verify _apply_crop_to_player_anchor_data also filters out-of-crop player's clothing
    from mtt.models import PlayerClothingProfile

    prof_in = PlayerClothingProfile(upper=np.ones(4, dtype=np.float32), lower=np.ones(4, dtype=np.float32), samples=1, locked=True)
    prof_out = PlayerClothingProfile(upper=np.zeros(4, dtype=np.float32), lower=np.zeros(4, dtype=np.float32), samples=1, locked=True)
    cropped_data = _apply_crop_to_player_anchor_data(
        {
            "boxes": {1: (100.0, 140.0, 220.0, 420.0), 2: (590.0, 140.0, 635.0, 420.0)},
            "centers": {1: (160.0, 280.0), 2: (612.5, 280.0)},
            "handedness": {1: "left", 2: "right"},
            "clothing": {1: prof_in, 2: prof_out},
        },
        crop,
    )
    assert set(cropped_data["boxes"]) == {1}
    assert set(cropped_data["centers"]) == {1}
    assert set(cropped_data["handedness"]) == {1}
    assert set(cropped_data["clothing"]) == {1}
    assert cropped_data["clothing"][1] is prof_in

    # Verify detect_court translates scalar TableConfig when crop_rect is enabled
    p1, p2 = _demo_player(False), _demo_player(True)
    video_path = make_synthetic_video(workspace / "table_crop.mp4", p1, p2)
    detected = detect_court(
        video_path,
        table=TableConfig(net_x=320.0, net_top_y=250.0, table_y=290.0, length_px=380.0),
        crop_rect=crop,
    )
    assert detected.width == 520 and detected.height == 400
    assert detected.net_x == pytest.approx(260.0)
    assert detected.net_top_y == pytest.approx(210.0)
    assert detected.table_y == pytest.approx(250.0)


def test_analyze_video_with_crop_rect_polygons_and_keyframes_aligns_player_anchors(workspace, monkeypatch):
    p1, p2 = _demo_player(False), _demo_player(True)
    source = make_synthetic_video(workspace / "crop_analyze.mp4", p1, p2)
    crop = (80, 40, 580, 440)  # cw=500, ch=400 inside 640x480

    # Build a deterministic pose backend returning poses normalized to the cropped frame (500x400)
    # p1 in original 640x480 has center around x ~ 0.18 * 640 = 115.2 px; let's place two players
    # well inside the crop: left player around original x=190 (local 110 -> 0.22),
    # right player around original x=470 (local 390 -> 0.78).
    def shift_pose(frame, target_norm_x, w, h):
        base_x = 0.5 * (frame.landmarks[11].x + frame.landmarks[12].x)
        dx = target_norm_x - base_x
        pts = [
            type(lm)(
                float(np.clip(lm.x + dx, 0.02, 0.98)),
                float(np.clip((lm.y * 480.0 - crop[1]) / h, 0.02, 0.98)),
                lm.z,
                lm.visibility,
            )
            for lm in frame.landmarks
        ]
        return PoseFrame(frame.frame_index, frame.timestamp, pts, w, h)

    observed_frame_shapes = []

    class FakeCroppedPoseBackend:
        def __init__(self, *args, **kwargs):
            self.idx = 0

        def estimate(self, frame_bgr, timestamp_ms):
            h, w = frame_bgr.shape[:2]
            observed_frame_shapes.append((w, h))
            i = min(89, max(0, round(timestamp_ms / 1000.0 * 30)))
            left_pose = shift_pose(p1.frames[i], 0.22, w, h)
            right_pose = shift_pose(p2.frames[i], 0.78, w, h)
            return [left_pose, right_pose]

        def close(self):
            pass

    monkeypatch.setattr(pose_mod, "_estimator", lambda *a, **kw: FakeCroppedPoseBackend())

    # Intentionally assign ID 1 to the RIGHT player (original x ~ 470, y ~ 260) and
    # ID 2 to the LEFT player (original x ~ 190, y ~ 260) in full-frame pixel coordinates!
    # Without subtracting crop[:2]=(80,40), right player's center 470 / 500 = 0.94 (off by +0.16 > 0.12 gate!)
    # and left player's center 190 / 500 = 0.38 (off by +0.16 > 0.12 gate!), failing position lock!
    kf = CalibrationKeyframe(
        frame_index=15,
        time_sec=0.5,
        scene_id=1,
        source="manual",
        table_polygon=[(130.0, 260.0), (510.0, 260.0), (530.0, 320.0), (110.0, 320.0)],
        net_polygon=[(315.0, 240.0), (325.0, 240.0), (325.0, 290.0), (315.0, 290.0)],
        selected_player_ids=(1, 2),
        player_boxes={
            1: (420.0, 130.0, 520.0, 390.0),  # original center (470, 260) -> local (390, 220) -> norm (0.78, 0.55)
            2: (140.0, 130.0, 240.0, 390.0),  # original center (190, 260) -> local (110, 220) -> norm (0.22, 0.55)
        },
        handedness={1: "right", 2: "right"},
    )

    captured_initial_positions = {}
    orig_continue = __import__("mtt.tracker", fromlist=["_continue_identities"])._continue_identities

    def spy_continue(identities, *args, **kwargs):
        if not captured_initial_positions:
            captured_initial_positions.update(identities.positions)
        return orig_continue(identities, *args, **kwargs)

    monkeypatch.setattr("mtt.tracker._continue_identities", spy_continue)

    out_dir = workspace / "crop_out"
    report = analyze_video(
        source,
        out_dir,
        track_ball=True,
        table_polygon=[(130.0, 260.0), (510.0, 260.0), (530.0, 320.0), (110.0, 320.0)],
        net_polygon=[(315.0, 240.0), (325.0, 240.0), (325.0, 290.0), (315.0, 290.0)],
        calibration_keyframes=[kf],
        clip_config=ClipConfig(
            start_sec=0.0,
            end_sec=3.0,
            preview_sec=0.5,
            skip_mode="off",
            crop_rect=crop,
        ),
        compute_config=ComputeConfig(mode="cpu", enable_api_coach=False, max_players=2),
    )

    # Every pose estimation call (including preview_players!) must receive cropped 500x400 frames
    assert observed_frame_shapes
    assert all(shape == (500, 400) for shape in observed_frame_shapes)

    # Verify report files exported cleanly (including allow_nan=False report.json with _court_calibration float32 fix)
    for filename in ("report.json", "report.md", "report.html", "metrics.csv", "metrics.png", "annotated.mp4"):
        assert (out_dir / filename).is_file()

    exported = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert exported["metadata"]["crop_rect"] == list(crop)
    assert exported["court"]["width"] == 500 and exported["court"]["height"] == 400
    assert len(report.players) == 2

    # Verify player 1 locked onto the RIGHT player (norm x ~ 0.78) and player 2 onto LEFT player (norm x ~ 0.22)
    by_id = {p.player_id: p for p in report.players}
    assert set(by_id) == {1, 2}
    assert len(by_id[1].strokes) >= 1
    assert len(by_id[2].strokes) >= 1
    assert captured_initial_positions[(1, 1)] == pytest.approx((0.78, 0.55))
    assert captured_initial_positions[(1, 2)] == pytest.approx((0.22, 0.55))


def test_refine_strokes_forwards_crop_rect_to_video_readers(workspace, monkeypatch):
    seq = PoseSequence(
        [PoseFrame(i, i / 30.0, list(_synthetic_sequence(20).frames[i].landmarks), 500, 400) for i in range(20)],
        fps=30.0,
        width=500,
        height=400,
    )
    stroke = Stroke(
        start_frame=2,
        impact_frame=10,
        end_frame=18,
        phases={"backswing": (2, 8), "impact": (9, 11), "follow_through": (12, 18)},
        label="forehand",
    )
    seen_crops = []

    def fake_read_frames_at(path, indices, *, crop_rect=None):
        seen_crops.append(crop_rect)
        return {idx: np.zeros((400, 500, 3), dtype=np.uint8) for idx in indices}

    monkeypatch.setattr(api_stroke_classifier, "read_frames_at", fake_read_frames_at)
    monkeypatch.setattr(
        api_stroke_classifier.api_calibration,
        "_resolve_runtime_provider",
        lambda prov: type("P", (), {"api_key": "dummy-key"})(),
    )
    monkeypatch.setattr(
        api_stroke_classifier.api_calibration,
        "chat_completion",
        lambda prov, msgs: '{"strokes":[{"id":1,"technique":"forehand_loop","confidence":0.9,"evidence":"动作完整","advice":"保持重心"}]}',
    )

    crop = (80, 40, 580, 440)
    warnings = api_stroke_classifier.refine_strokes(
        workspace / "dummy.mp4",
        {1: seq},
        {1: [stroke]},
        ComputeConfig(mode="hybrid", enable_api_stroke_refiner=True),
        crop_rect=crop,
    )
    assert warnings == []
    assert seen_crops == [crop]
    assert stroke.technique == "forehand_loop"
    assert stroke.technique_source == "api_vision"

