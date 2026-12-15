from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from mtt import BallPoint, BallTrack
from mtt.ball import BallFilter, MotionDetector, TableConfig, analyze_track
from mtt.comparison import dtw_compare, load_builtin_template
from mtt.metrics import compute_stroke_metrics
from mtt.pipeline import _demo_player, _synthetic_sequence
from mtt.segmentation import refine_impacts, segment_strokes
from mtt.tracker import PlayerTracker, parse_players, stable_sequences


def person(x, index=0):
    frame = _synthetic_sequence(1).frames[0]
    frame.frame_index = index
    for p in frame.landmarks:
        p.x += x - .5
    return frame


def test_crossing_reordered_detections_and_dropout():
    tracker = PlayerTracker()
    history = []
    for i in range(11):
        a, b = person(.25 + i*.05, i), person(.75 - i*.05, i)
        poses = [b] if i == 5 else [b, a]
        history.append(tracker.update(i, poses))
        if i != 5:
            assert history[-1][1] is a
            assert history[-1][2] is b
        else:
            assert not history[-1]  # 两人同一位置且无外观证据，避免强制归属。
    tracks = stable_sequences(history, 30, 640, 480)
    assert not tracks[1].frames[5].landmarks
    assert tracks[1].frames[-1].point("nose").x == pytest.approx(.75)


def test_reject_flash_and_background():
    tracker = PlayerTracker()
    history = []
    tiny = person(.55)
    for p in tiny.landmarks:
        p.y = .5 + p.y*.1
    for i in range(10):
        frame = tracker.update(i, [person(.85 if i == 6 else .2, i), person(.01), tiny])
        assert len(frame) == 1
        history.append(frame)
    assert 1 not in history[6] and 1 in history[7]
    tracks = stable_sequences(history, 30, 640, 480)
    assert list(tracks) == [1] and not tracks[1].frames[6].landmarks


def test_appearance_breaks_ambiguous_match_and_hook_is_optional():
    hook = Mock(return_value=None)
    tracker = PlayerTracker(enable_reid=True, face_hook=hook)
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[:, :320] = (0, 0, 255)
    frame[:, 320:] = (255, 0, 0)
    first = tracker.update(0, [person(.4), person(.6)], frame)
    assert sorted(first) == [1, 2]
    tracker.update(1, [], frame)
    red = person(.55)
    result = tracker.update(2, [person(.45), red], frame[:, ::-1].copy())
    assert result[1] is red
    assert hook.call_count == 4
    PlayerTracker(face_hook=hook).update(0, [red], frame)
    assert hook.call_count == 4


def test_selection_validation():
    assert parse_players("all") is None
    assert parse_players("2, 1,2") == [1, 2]
    for value in ("", "1,", "0", "all,1", "-2"):
        with pytest.raises(ValueError):
            parse_players(value)


def test_joint_geometry_and_template_alignment():
    seq = _demo_player(False)
    stroke = segment_strokes(seq)[0]
    m = compute_stroke_metrics(seq, stroke)
    f = seq.frames[stroke.impact_frame]
    assert m.stance_width == pytest.approx(abs(f.point("left_ankle").x-f.point("right_ankle").x))
    assert m.lateral_excursion > 0 and m.shoulder_tilt > 0 and m.trunk_lean > 0
    assert 0 < m.ankle_angle < 180 and 0 < m.wrist_angle < 180
    assert m.impact_offset_x == pytest.approx(f.point("right_wrist").x -
                                              sum(f.landmarks[j].x for j in [11, 12, 23, 24])/4)
    assert m.impact_offset_y < 0
    comparison = dtw_compare(m, load_builtin_template(stroke.label))
    assert set(m.feature_series) <= comparison.feature_distances.keys()
    assert dtw_compare(m, m).distance == 0


def test_hidden_hand_and_toe_not_reported_as_measured():
    seq = _demo_player(False)
    stroke = segment_strokes(seq)[0]
    seq.frames[stroke.impact_frame].landmarks[32].visibility = .2
    for f in seq.frames:
        f.landmarks[20].visibility = .2
    m = compute_stroke_metrics(seq, stroke)
    assert m.ankle_angle is None and m.wrist_angle is None
    assert "wrist_angle" not in m.feature_series and "ankle_angle" in m.feature_series


@pytest.mark.parametrize("color", [(255, 255, 255), (0, 155, 255)])
def test_detector_rejects_static_spots(color):
    detector = MotionDetector()
    image = np.zeros((240, 320, 3), np.uint8)
    cv2.circle(image, (30, 50), 4, color, -1)
    assert detector.detect(image) == []
    cv2.circle(image, (90, 90), 4, color, -1)
    assert detector.detect(image) == [(90, 90)]
    assert not detector.detect(image)


def test_kalman_short_gaps_and_long_gap_reset():
    tracker = BallFilter(640, 1)
    tracker.update(0, [(50, 50)])
    tracker.update(1, [(60, 51)])
    prediction = tracker.update(2, [(600, 160)])
    assert prediction.predicted and prediction.x == pytest.approx(70, abs=1)
    assert prediction.y > 51
    assert tracker.update(3, []).predicted and tracker.update(4, []).predicted
    assert tracker.update(5, []) is None
    assert tracker.update(6, [(350, 150)]).x == 350


def test_crossing_interpolation_speed_and_missing_data():
    calibration = TableConfig(105, 90, 120, 274).resolve(320, 240)
    points = [BallPoint(i, 80+10*i, 70) for i in range(5)]
    track = analyze_track(points, 30, 240, calibration)
    assert track.speed_px_s == 300 and track.speed_m_s == pytest.approx(3)
    assert track.crossings[0]["height_cm"] == pytest.approx(20)
    assert track.crossings[0]["height_normalized"] == pytest.approx(20/240)
    assert track.spin == "unknown"
    points[3].predicted = True
    assert not analyze_track(points, 30, 240, calibration).crossings
    with pytest.raises(ValueError):
        TableConfig(net_top_y=180, table_y=100).resolve(320, 240)


def test_detect_table_edge_and_manual_precedence():
    frame = np.zeros((240, 320, 3), np.uint8)
    cv2.line(frame, (50, 170), (270, 170), (255, 255, 255), 2)
    table = TableConfig(net_x=165).resolve(320, 240, frame)
    assert table["source"] == "edge" and table["net_x"] == 165
    assert table["table_y"] == pytest.approx(170, abs=3)
    assert table["length_px"] == pytest.approx(220, abs=4)
    assert TableConfig().resolve(320, 240, frame*0)["source"] == "proportion"


@pytest.mark.parametrize("ax,ay,expected", [(0, 9.81, "no_spin"), (0, 15, "topspin"),
                                           (0, 5, "backspin"), (7, 10, "sidespin")])
def test_spin_trends(ax, ay, expected):
    calibration = TableConfig(160, 140, 155, 274).resolve(320, 240)
    points = [BallPoint(i, 10+8*i+50*ax*(i/30)**2, 60+50*ay*(i/30)**2) for i in range(12)]
    track = analyze_track(points, 30, 240, calibration)
    assert track.spin == expected and "加速度" in track.spin_reason


def test_contact_needs_real_nearby_turn_and_rebuilds_phases():
    seq = _demo_player(False)
    strokes = segment_strokes(seq)
    track = BallTrack([BallPoint(15, 145, 207), BallPoint(45, 500, 207),
                       BallPoint(75, 145, 207, True)], turns=[15, 45, 75])
    refine_impacts({1: seq}, {1: strokes}, track)
    s = strokes[0]
    assert s.impact_frame == 15 and s.raw_impact_frame == 16
    assert s.phases["impact"] == (15, 15) and s.phases["backswing"][1] == 14
    assert all(t.impact_source == "wrist_peak" for t in strokes[1:])
    assert track.contacts == {15: 1}
