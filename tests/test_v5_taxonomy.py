import json
from unittest.mock import Mock

import pytest

from mtt.comparison import technique_advice
from mtt.models import (
    LANDMARK_INDEX, TECHNIQUES, BallPoint, BallTrack, CourtGeometry, Landmark,
    PoseFrame, PoseSequence, Stroke, StrokeMetrics,
)
from mtt.segmentation import refine_impacts
from mtt.taxonomy import classify_strokes


START, IMPACT, END = 8, 14, 17
FPS, SIZE, TORSO = 30, 1000, .20
COURT = CourtGeometry(
    SIZE, SIZE, table_polygon=((300, 540), (700, 540), (700, 640), (300, 640)),
    table_y=600, orientation="side", confidence=.9, source="manual",
)


def swing(label, dx, rise, *, x=.17, y=.53, snap=False, steady=False, side="right", ready=False):
    progress = tuple(i / 9 for i in range(10)) if steady else (0, .02, .07, .16, .34, .54, .76, .89, .96, 1)
    frames = []
    other = "left" if side == "right" else "right"
    for i in range(END + 1):
        t = progress[max(0, i - START)]
        wx = x + (1 if side == "right" else -1) * dx * TORSO * t
        wy = y - rise * TORSO * t
        points = [Landmark(0, 0, visibility=0) for _ in LANDMARK_INDEX]
        coords = {
            side + "_shoulder": (x, .44), side + "_hip": (x, .64),
            side + "_elbow": (wx - .04, wy),
            side + "_wrist": (wx, wy),
            side + "_index": (wx, wy + .022) if snap and i >= IMPACT else (wx + .022, wy),
        }
        if ready:
            coords[other + "_wrist"] = (x - .03, y)
        for name, point in coords.items():
            points[LANDMARK_INDEX[name]] = Landmark(*point)
        frames.append(PoseFrame(i, i / FPS, points, SIZE, SIZE))
    stroke = Stroke(START, IMPACT, END, {
        "backswing": (START, IMPACT - 1), "impact": (IMPACT, IMPACT),
        "follow_through": (IMPACT + 1, END),
    }, label=label, active_side=side)
    return PoseSequence(frames, FPS, SIZE, SIZE), stroke


def observed_ball(sequence, stroke, setup):
    wrist = sequence.frames[stroke.impact_frame].point(f"{stroke.active_side}_wrist")
    x, y = wrist.x * SIZE, wrist.y * SIZE
    offsets = [110, 80, 45, 20, 0, 8, 20, 45, 60] if setup == "ball_toss" else [60] * 9
    points = [BallPoint(i, x, y + dy - offsets[-1])
              for i, dy in enumerate(offsets, start=stroke.impact_frame - len(offsets) + 1)]
    return BallTrack(points=points)


CASES = [
    ("forehand_drive", "forehand", .65, .08, {}),
    ("backhand_drive", "backhand", .65, .08, {}),
    ("forehand_loop", "forehand", .54, .64, {}),
    ("backhand_loop", "backhand", .54, .64, {"x": .83, "side": "left"}),
    ("forehand_flick", "forehand", .40, .23, {"x": .43}),
    ("backhand_flick", "backhand", .40, .23, {"x": .43, "snap": True}),
    ("forehand_smash", "forehand", .88, -.24, {"y": .39}),
    ("backhand_smash", "backhand", .55, .04, {"snap": True}),
    ("forehand_push", "forehand", .37, -.17, {"x": .43}),
    ("backhand_push", "backhand", .37, -.17, {"x": .43}),
    ("forehand_serve", "forehand", .65, .08, {}),
    ("backhand_serve", "backhand", .65, .08, {}),
    ("chop", "other", .55, -.70, {"y": .42}),
    ("block", "other", .24, 0, {"x": .43}),
    ("lob", "other", .34, .80, {"steady": True}),
]


@pytest.mark.parametrize("code,label,dx,rise,options", CASES, ids=[case[0] for case in CASES])
def test_all_techniques(code, label, dx, rise, options):
    sequence, stroke = swing(label, dx, rise, **options)
    track = first = None
    if code.endswith("_serve"):
        track = observed_ball(sequence, stroke, "ball_toss" if label == "forehand" else "stationary_ball")
        first = IMPACT
    metrics = [StrokeMetrics(label=label, wrist_angle=135.)]
    assert classify_strokes(sequence, [stroke], metrics, court=COURT, ball=track, first_impact=first) is None
    assert (stroke.technique, stroke.technique_zh, stroke.technique_source) == (code, TECHNIQUES[code], "local_rules")
    assert (stroke.label, stroke.scene_id, stroke.rally_id, stroke.raw_impact_frame) == (label, None, None, IMPACT)
    assert stroke.technique_advice == technique_advice(code)
    assert stroke.technique_evidence and .5 <= stroke.technique_confidence <= 1
    assert stroke.technique_features["wrist_angle_deg"] == 135.
    json.dumps(stroke.technique_features, allow_nan=False)


def test_every_code_has_distinct_chinese_advice():
    assert {case[0] for case in CASES} == set(TECHNIQUES) - {"other", "unknown"}
    suggestions = [technique_advice(code) for code in TECHNIQUES]
    assert len(set(suggestions)) == len(TECHNIQUES)
    assert all(any("\u4e00" <= c <= "\u9fff" for c in advice) for advice in suggestions)
    assert technique_advice("unsupported") == technique_advice("unknown")


@pytest.mark.parametrize("first,prior_bounce,predicted,expected", [
    (IMPACT, False, False, "forehand_serve"),
    (IMPACT - 1, False, False, "forehand_drive"),
    (None, False, False, "forehand_drive"),
    (IMPACT, True, False, "forehand_drive"),
    (IMPACT, False, True, "forehand_drive"),
])
def test_serve_needs_rally_first_contact_and_real_setup(first, prior_bounce, predicted, expected):
    sequence, stroke = swing("forehand", .65, .08)
    track = observed_ball(sequence, stroke, "ball_toss")
    if prior_bounce:
        track.bounces.append(IMPACT - 3)
    if predicted:
        for point in track.points:
            point.predicted = True
    classify_strokes(sequence, [stroke], [], ball=track, court=COURT, first_impact=first)
    assert stroke.technique == expected
    assert stroke.technique_features["first_impact"] is (first == IMPACT)


def test_static_two_hand_setup_without_ball_and_moving_incoming_ball():
    sequence, stroke = swing("backhand", .62, .08, ready=True)
    classify_strokes(sequence, [stroke], [], court=COURT, first_impact=IMPACT)
    assert stroke.technique == "backhand_serve"
    assert stroke.technique_features["serve_setup"] == "stationary_pose"
    track = observed_ball(sequence, stroke, "stationary_ball")
    for point in track.points:
        point.x += (IMPACT - point.frame_index) * 25
    classify_strokes(sequence, [stroke], [], court=COURT, ball=track, first_impact=IMPACT)
    assert stroke.technique == "backhand_drive"
    assert "serve_setup" not in stroke.technique_features


def test_same_short_stroke_at_table_edge():
    inside = swing("forehand", .4, .23, x=.245)
    outside = swing("forehand", .4, .23, x=.235)
    for sequence, stroke in (inside, outside):
        classify_strokes(sequence, [stroke], [], court=COURT)
    assert inside[1].technique_features["table_zone"] == "inside"
    assert inside[1].technique == "forehand_flick"
    assert outside[1].technique_features["table_zone"] == "outside"
    assert outside[1].technique == "forehand_drive"


def test_end_view_uses_table_depth():
    court = CourtGeometry(SIZE, SIZE, table_polygon=((400, 480), (600, 480), (750, 650), (250, 650)),
                          table_y=576, orientation="end", source="manual")
    for y, code, zone in ((.57, "forehand_flick", "inside"), (.71, "forehand_drive", "outside")):
        sequence, stroke = swing("forehand", .4, .23, x=.45, y=y)
        classify_strokes(sequence, [stroke], [], court=court)
        assert (stroke.technique, stroke.technique_features["table_zone"]) == (code, zone)


@pytest.mark.parametrize("broken_flight", [False, True])
def test_spin_uses_only_contiguous_outgoing_observations(broken_flight):
    sequence, stroke = swing("forehand", .40, .17)
    wrist = sequence.frames[IMPACT].point("right_wrist")
    points = []
    for i in range(9):
        t = i / FPS
        points.append(BallPoint(IMPACT + i, wrist.x * SIZE + i * 10,
                                wrist.y * SIZE - i * 6 + .5 * (18 / 2.74 * 400) * t**2))
    if broken_flight:
        points[4].predicted = True
    ball = BallTrack(points=points, spin="backspin", calibration={"length_px": 400., "table_y": 600.})
    classify_strokes(sequence, [stroke], [], court=COURT, ball=ball)
    assert stroke.technique_features["spin"] == ("unknown" if broken_flight else "topspin")
    assert stroke.technique == ("forehand_drive" if broken_flight else "forehand_loop")


def test_no_court_no_ball_and_missing_points():
    sequence, stroke = swing("forehand", .65, .08)
    classify_strokes(sequence, [stroke], [])
    assert stroke.technique == "forehand_drive"
    assert stroke.technique_features["table_zone"] == "unknown"
    for frame in sequence.frames[START:]:
        frame.landmarks = []
    classify_strokes(sequence, [stroke], [], court=COURT)
    assert stroke.technique == "unknown"
    assert stroke.technique_confidence == 0
    assert stroke.technique_advice == technique_advice("unknown")
    assert stroke.technique_features["contact_position_source"] == "unknown"


def test_partial_landmarks_and_invalid_interval():
    sequence, stroke = swing("forehand", .53, .18)
    sequence.frames[START + 2].landmarks[LANDMARK_INDEX["right_wrist"]].x = float("nan")
    sequence.frames[IMPACT].landmarks[LANDMARK_INDEX["right_index"]].visibility = .49
    sequence.frames[IMPACT].landmarks[LANDMARK_INDEX["right_wrist"]].visibility = .49
    classify_strokes(sequence, [stroke], [], court=COURT)
    assert stroke.technique == "forehand_drive"
    assert stroke.technique_features["contact_position_source"] == "unknown"
    assert stroke.technique_features["pose_coverage"] == .8
    json.dumps(stroke.technique_features, allow_nan=False)
    classify_strokes(PoseSequence([]), [stroke], [])
    assert stroke.technique == "unknown"


def test_observed_action_with_no_class():
    sequence, stroke = swing("other", .63, .04)
    classify_strokes(sequence, [stroke], [])
    assert stroke.technique == "other"


def test_refine_impact_handles_no_ball_and_ignores_unusable_contacts():
    sequence, stroke = swing("forehand", .65, .08)
    sequences, strokes = {1: sequence}, {1: [stroke]}
    assert refine_impacts(sequences, strokes, None) == []
    contact = IMPACT + 1
    wrist = sequence.frames[contact].point("right_wrist")
    points = [
        BallPoint(IMPACT - 1, float("nan"), 0),
        BallPoint(IMPACT, 170, 500, predicted=True),
        BallPoint(contact, wrist.x * SIZE, wrist.y * SIZE),
    ]
    track = BallTrack(points=points, turns=[-1, IMPACT - 1, IMPACT, contact, END + 1])
    sequence.width = sequence.height = 0
    assert len(refine_impacts(sequences, strokes, track)) == 1
    assert (stroke.impact_frame, stroke.raw_impact_frame, stroke.impact_source) == (contact, IMPACT, "ball_contact")
    assert track.contacts == {contact: 1}
    assert stroke.phases["backswing"] == (START, contact - 1)
    assert stroke.phases["follow_through"] == (contact + 1, END)


def test_ball_far_from_wrist_is_ignored():
    sequence, stroke = swing("forehand", .4, .23, x=.43)
    ball = BallTrack(points=[BallPoint(IMPACT, 900, 800)])
    classify_strokes(sequence, [stroke], [], ball=ball, court=COURT)
    assert stroke.technique == "forehand_flick"
    assert stroke.technique_features["contact_position_source"] == "wrist"


def test_spin_window_stops_at_next_contact(monkeypatch):
    sequence, stroke = swing("forehand", .41, .20)
    wrist = sequence.frames[IMPACT].point("right_wrist")
    ball = BallTrack(points=[BallPoint(IMPACT + i, wrist.x * SIZE + i, wrist.y * SIZE)
                             for i in range(10)], contacts={IMPACT: 1, IMPACT + 6: 2},
                     calibration={"length_px": 400.})
    estimate = Mock(return_value=("topspin", ""))
    monkeypatch.setattr("mtt.taxonomy.estimate_spin", estimate)
    classify_strokes(sequence, [stroke], [], ball=ball, court=COURT)
    local_track, fps = estimate.call_args.args
    assert fps == FPS
    assert [point.frame_index for point in local_track.points] == list(range(IMPACT, IMPACT + 6))
    assert stroke.technique_features["spin_source"] == "outgoing_ball"
