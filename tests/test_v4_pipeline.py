"""V4 锚点、跨机位身份和原片时间轴回归。"""

import json
from dataclasses import replace

import numpy as np
import pytest

from mtt import pipeline, pose, rally, video
from mtt.models import (BallDiagnostics, BallPoint, BallTrack, ClipConfig, ComputeConfig,
                        CourtGeometry, FrameSpan, PlayerClothingProfile,
                        PreviewAnchor, RallySegment, SceneSegment, Stroke, StrokeMetrics,
                        VideoScanResult)
from mtt.reporting import export_frame
from mtt.tracker import PlayerTracker, TrackingIdentities, preview_players, stable_sequences


@pytest.fixture
def source(workspace):
    poses = pipeline._synthetic_sequence(90)
    return video.make_synthetic_video(workspace / "input.mp4", poses)


def test_later_preview_reads_anchor_and_scopes_court(source, monkeypatch):
    calls = []
    geometry = CourtGeometry(640, 480)

    class Estimator:
        def estimate(self, image, timestamp):
            calls.append(timestamp)
            return pipeline._demo_player(True).frames[0], pipeline._demo_player(False).frames[0]

        def close(self):
            calls.append("closed")

    def court(path, **kwargs):
        assert path == source
        assert kwargs["frame_span"] == FrameSpan(30, 70)
        assert kwargs["anchor_frame"] == 48
        return geometry

    monkeypatch.setattr("mtt.court.detect_court", court)
    monkeypatch.setitem(pose._BACKENDS, "v4-preview", Estimator)
    anchor = preview_players(source, time_sec=1.6, scene_id=2, frame_span=FrameSpan(30, 70),
                             backend="v4-preview")
    image, ids, layout = anchor
    assert isinstance(anchor, PreviewAnchor) and image.shape == (480, 640, 3)
    assert (anchor.frame_index, anchor.scene_id, ids, layout) == (48, 2, [1, 2], geometry)
    assert anchor.centers[1][0] < anchor.centers[2][0]
    assert anchor.boxes[1][0] < anchor.centers[1][0] < anchor.boxes[1][2]
    assert calls == [1600, "closed"]
    with pytest.raises(ValueError, match="不在所选机位"):
        preview_players(source, 19, frame_span=FrameSpan(30, 70))


def test_anchor_tracks_both_directions_and_keeps_fixed_clothing(monkeypatch):
    from mtt import tracker

    court = CourtGeometry(640, 480)
    base = pipeline._synthetic_sequence(12).frames
    blue = np.array([1., 0., 0.])
    red = np.array([0., 1., 0.])
    black = np.array([0., 0., 1.])

    def clothing(image, person):
        return ((blue, black) if person.landmarks[0].z == 1 else (red, black)), True

    monkeypatch.setattr(tracker, "_clothing", clothing)
    image = np.zeros((480, 640, 3), np.uint8)

    def history(swap=False, similar=False):
        player_tracker = PlayerTracker(court=court)
        observations = []
        for i, frame in enumerate(base):
            players = []
            for j, start in enumerate((.28, .70), 1):
                x = (1 - start if swap else start) + .008 * i
                points = [replace(p, x=p.x - .5 + x, z=1 if similar else j) for p in frame.landmarks]
                players.append(replace(frame, landmarks=points))
            observations.append(player_tracker.update(i, players[::-1], image))
        return observations

    observations = history()
    person = observations[6][1]
    center, bounds, _ = tracker._geometry(person, court)
    anchor = PreviewAnchor(106, 1, image, [4], court,
                           boxes={4: tuple((bounds * [640, 480]).ravel())},
                           centers={4: tuple(center * [640, 480])},
                           clothing={4: PlayerClothingProfile(blue, black, 1, True)})
    identities = TrackingIdentities(anchor, (4,))
    info = {}
    players = stable_sequences(observations, 30, 640, 480, court=court, max_players=1,
                               identities=identities, scene_id=1, frame_offset=100, info=info)
    assert list(players) == [4]
    assert all(frame.point("nose").z == 1 for frame in players[4].frames)
    assert info == {"locked_players": [4], "identity_ambiguous": False}

    players = stable_sequences(history(swap=True), 30, 640, 480, court=court, max_players=1,
                               identities=identities, scene_id=2, frame_offset=200, info=info)
    assert players[4].frames[0].point("nose").x == pytest.approx(.72)
    assert identities.templates[4][0] is blue
    players = stable_sequences(history(swap=True, similar=True), 30, 640, 480, court=court, max_players=1,
                               identities=identities, scene_id=3, frame_offset=300, info=info)
    assert not players and info["identity_ambiguous"]


@pytest.fixture
def scan(source):
    info = video.probe_video(source)
    court = CourtGeometry(info.width, info.height)
    scenes = [
        SceneSegment(1, 0, 60, 0., 2., is_primary=True, court=court),
        SceneSegment(2, 60, 90, 2., 3., kind="slow_motion", court=court),
    ]
    rallies = [
        RallySegment(1, 1, 0, 18, 0., .6),
        RallySegment(2, 1, 18, 43, .6, 43 / 30, status="idle", selected=False),
        RallySegment(3, 1, 43, 60, 43 / 30, 2.),
        RallySegment(4, 2, 60, 90, 2., 3., status="skipped", selected=False),
    ]
    return VideoScanResult(info, scenes, rallies, video_path=str(source))


@pytest.mark.parametrize("mode,output_frames", [("compact", 40), ("full", 90)])
def test_selection_restore_and_original_coordinates(source, scan, workspace, monkeypatch, mode, output_frames):
    sessions, detectors, spans, calibrations = [], [], [], []

    class Detector:
        device = "cpu"

        def __init__(self):
            self.resets = self.closes = 0
            detectors.append(self)

        def reset(self):
            self.resets += 1

        def close(self):
            self.closes += 1

    def schedule(path, config, backend, info, **kwargs):
        span = kwargs["frame_span"]
        spans.append(span)
        sessions.append(kwargs["session"])
        if span.start_frame == 60:
            info["identity_ambiguous"] = True
        sequence = pipeline._synthetic_sequence(len(span))
        return ({2 if span.start_frame == 60 else 1: sequence}, None)

    def track(path, sequence, table, detector, **kwargs):
        span = kwargs["frame_span"]
        assert len(sequence.frames) == len(span)
        speed = 900. if span.start_frame == 60 else 30.
        return BallTrack(points=[BallPoint(1, 20., 30., speed_px_s=speed)],
                         crossings=[{"frame": 1, "height_cm": 5.}], bounces=[2], turns=[2], contacts={1: 1},
                         calibration={"estimated": False},
                         speed_px_s=speed, speed_m_s=speed / 10,
                         diagnostics=BallDiagnostics(total_frames=len(span), detected_frames=1))

    def measure(players, ball):
        return ({k: [Stroke(0, 1, 2, {"impact": (1, 1)}, raw_impact_frame=0)] for k in players},
                {k: [StrokeMetrics(wrist_peak_speed=3., feature_series={"wrist_speed": [2., 3.]})]
                 for k in players})

    write = pipeline.write_annotated_video

    def annotated(*args, sequences, timeline, **kwargs):
        original = list(range(20, 24)) + list(range(30, 36)) + list(range(60, 90))
        assert [f.frame_index for f in sequences[1].frames] == original
        assert not any(f.landmarks for f in sequences[1].frames[-30:])
        assert not any(f.landmarks for f in sequences[2].frames[:10])
        assert list(timeline.spans) == spans
        return write(*args, sequences=sequences, timeline=timeline, **kwargs)

    def unexpected(*args, **kwargs):
        pytest.fail("应复用扫描")

    def calibrate(path, *, frame_span, anchor_frame, **kwargs):
        assert path == source and anchor_frame in frame_span
        calibrations.append(frame_span)
        return CourtGeometry(640, 480, confidence=.85, source="auto")

    monkeypatch.setattr(rally, "scan_video_segments", unexpected)
    monkeypatch.setattr(pipeline, "detect_court", calibrate)
    monkeypatch.setattr(pipeline, "scheduled_analysis", schedule)
    monkeypatch.setattr(pipeline, "detect_ball", track)
    monkeypatch.setattr(pipeline, "_measure", measure)
    monkeypatch.setattr(pipeline, "write_annotated_video", annotated)
    config = ClipConfig(skip_mode="smart", export_mode=mode, selected_rallies=(4,),
                        force_keep_spans=(FrameSpan(20, 24), FrameSpan(30, 34), FrameSpan(33, 36)))
    report = pipeline.analyze_video(source, workspace / mode, clip_config=config, scan_result=scan,
                                    ball_detector_factory=Detector)
    assert len(set(sessions)) == len(detectors) == 1
    assert detectors[0].resets == 2 and detectors[0].closes == 1
    assert calibrations == [FrameSpan(0, 60), FrameSpan(60, 90)]
    assert all(s.court.confidence == .85 for s in report.scenes)
    assert report.frame_count == 40 and report.clip_summary["kept_ratio"] == pytest.approx(40 / 90)
    assert report.clip_summary["skipped_idle_sec"] == .5
    assert [(s.start_frame, s.impact_frame, s.end_frame, s.phases["impact"], s.scene_id, s.rally_id)
            for s in report.strokes] == [(20, 21, 22, (21, 21), 1, 2), (30, 31, 32, (31, 31), 1, 2)]
    assert [s.raw_impact_frame for s in report.strokes] == [20, 30]
    assert [m.stroke_index for m in report.metrics] == [0, 1]
    assert report.players[1].metrics[0].wrist_peak_speed is None
    assert report.ball.speed_m_s == 3 and report.scenes[1].stats["speed_m_s"] is None
    assert report.ball.points[-1].speed_px_s is None
    assert report.ball.diagnostics.detected_frames == 3
    assert report.ball.bounces == [22, 32, 62] and report.ball.turns == [22, 32, 62]
    assert report.ball.crossings[-1]["frame"] == 61 and report.ball.contacts[61] == 1
    assert report.scenes[1].identity_ambiguous and any("歧义" in warning for warning in report.warnings)
    assert not scan.scenes[1].identity_ambiguous and not scan.rallies[3].selected
    expected = (None, (0., 10 / 30)) if mode == "compact" else (0., (.6, 43 / 30))
    assert report.rallies[0].export_start_sec == expected[0]
    assert (report.rallies[1].export_start_sec, report.rallies[1].export_end_sec) == expected[1]
    assert report.rallies[1].kept_spans == [FrameSpan(20, 24), FrameSpan(30, 36)]
    assert export_frame(report, 32) == (6 if mode == "compact" else 32)
    assert export_frame(report, 25) == (None if mode == "compact" else 25)
    assert video.probe_video(report.output_files["annotated_video"]).frame_count == output_frames
    with open(report.output_files["json"], encoding="utf-8") as handle:
        data = json.load(handle)
    assert data["stage_timings"]["total"] >= data["stage_timings"]["pose"] > 0


@pytest.mark.parametrize("mode,selected,scene_mode,expected", [
    ("off", None, "all_valid", [FrameSpan(0, 60), FrameSpan(60, 90)]),
    ("off", (2, 4), "primary_only", [FrameSpan(18, 43)]),
    ("off", (4,), "all_valid", [FrameSpan(60, 90)]),
])
def test_off_cache_keeps_cuts_and_respects_manual_options(source, scan, mode, selected, scene_mode, expected):
    clip = ClipConfig(skip_mode=mode, selected_rallies=selected, scene_mode=scene_mode)
    bound = clip.frame_span(scan.video)
    assert pipeline._scan(source, scan.video, clip, bound, scan) is scan
    _, _, _, timeline = pipeline._clip_plan(scan, clip, bound)
    assert list(timeline.spans) == expected


def test_continuous_off_assigns_stroke_to_rally_at_impact(source, scan, workspace, monkeypatch):
    def schedule(path, config, backend, info, *, frame_span, **kwargs):
        return {1: pipeline._synthetic_sequence(len(frame_span))}, None

    def measure(players, ball):
        length = len(players[1].frames)
        return {1: [Stroke(length - 4, length - 3, length - 2)]}, {1: [StrokeMetrics()]}

    monkeypatch.setattr(pipeline, "scheduled_analysis", schedule)
    monkeypatch.setattr(pipeline, "_measure", measure)
    report = pipeline.analyze_video(source, workspace, clip_config=ClipConfig(), scan_result=scan,
                                    track_ball=False)
    assert report.frame_count == 90
    assert [(s.impact_frame, s.rally_id) for s in report.strokes] == [(57, 3), (87, 4)]
    assert report.scenes[0].stats["rally_ids"] == [1, 2, 3]


@pytest.mark.parametrize("clip", [ClipConfig(), ClipConfig(skip_mode="smart", start_sec=1., end_sec=1.4)])
def test_direct_single_scene(source, scan, monkeypatch, clip):
    def rescan(*args, **kwargs):
        pytest.fail("单机位直通不应扫描")

    monkeypatch.setattr(rally, "scan_video_segments", rescan)
    span = clip.frame_span(scan.video)
    direct = pipeline._scan(source, scan.video, clip, span, None)
    assert len(direct.scenes) == len(direct.rallies) == 1
    assert pipeline._clip_plan(direct, clip, span)[-1].spans == (span,)


def test_explicit_off_selection_scans_without_cache(source, scan, monkeypatch):
    def rescan(path, *, clip_config):
        assert path == source
        assert clip_config.selected_rallies is None
        return scan

    monkeypatch.setattr(rally, "scan_video_segments", rescan)
    clip = ClipConfig(selected_rallies=(2,), scene_mode="primary_only")
    span = clip.frame_span(scan.video)
    assert pipeline._scan(source, scan.video, clip, span, None) is scan
    assert pipeline._clip_plan(scan, clip, span)[-1].spans == (FrameSpan(18, 43),)


def test_preview_time_reuses_gpu_estimator(source, workspace, monkeypatch):
    events = []
    template = pipeline._synthetic_sequence(1).frames[0]

    class Estimator:
        def __init__(self):
            events.append("init")

        def estimate(self, image, timestamp):
            events.append(timestamp)
            return template

        def reset(self):
            events.append("reset")

        def close(self):
            events.append("close")

    monkeypatch.setattr(pose, "gpu_status", lambda: {"gpu_name": "mock"})
    monkeypatch.setitem(pose._BACKENDS, "v4-gpu", Estimator)
    config = ComputeConfig(mode="gpu", gpu_backend="v4-gpu", preview_ids=(1,), use_pipeline=False)
    clip = ClipConfig(start_sec=1., end_sec=1.5, preview_sec=1.3)
    report = pipeline.analyze_video(source, workspace / "anchor", compute_config=config,
                                    clip_config=clip, track_ball=False)
    assert report.frame_count == 15 and [p.player_id for p in report.players] == [1]
    assert events[:4] == ["init", 1300, "reset", 0] and events[-1] == "close"
    assert events.count("init") == events.count("close") == 1
    data = (workspace / "anchor" / "report.json").read_text(encoding="utf-8")
    assert '"clothing":' not in data and '"image":' not in data


@pytest.mark.parametrize("mode", ["compact", "full"])
def test_empty_selection_reports_zero_frames(source, scan, workspace, mode):
    clip = ClipConfig(skip_mode="smart", export_mode=mode, selected_rallies=())
    report = pipeline.analyze_video(source, workspace / mode, clip_config=clip, scan_result=scan)
    assert report.frame_count == 0 and not report.players
    assert report.clip_summary["kept_ratio"] == 0 and report.warnings
    if mode == "full":
        assert video.probe_video(report.output_files["annotated_video"]).frame_count == 90
    else:
        assert "annotated_video" not in report.output_files
