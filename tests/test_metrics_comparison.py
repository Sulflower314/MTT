import json
import math

import numpy as np

from mtt.comparison import dtw_compare, generate_suggestions, load_builtin_template
from mtt.metrics import compute_stroke_metrics
from mtt.models import Landmark, PoseFrame, PoseSequence, Stroke


def _pose_sequence(frame_count=12, fps=30.0):
    frames = []
    for index in range(frame_count):
        landmarks = [Landmark(0.5, 0.5) for _ in range(33)]
        # 构造一个右侧活动、左侧静止的合成姿态。
        landmarks[11] = Landmark(0.35, 0.35)
        landmarks[12] = Landmark(0.65, 0.35)
        landmarks[13] = Landmark(0.42, 0.50)
        landmarks[14] = Landmark(0.76, 0.50)
        landmarks[15] = Landmark(0.70, 0.62)
        landmarks[16] = Landmark(0.50 + index * 0.01, 0.62)
        landmarks[23] = Landmark(0.42, 0.65 + index * 0.002)
        landmarks[24] = Landmark(0.58, 0.65 + index * 0.002)
        landmarks[25] = Landmark(0.42, 0.82)
        landmarks[26] = Landmark(0.58, 0.82)
        landmarks[27] = Landmark(0.42, 0.98)
        landmarks[28] = Landmark(0.58, 0.98)
        frames.append(PoseFrame(index, index / fps, landmarks))
    return PoseSequence(frames, fps=fps)


def test_compute_metrics_from_synthetic_pose():
    sequence = _pose_sequence()
    stroke = Stroke(2, 7, 10, label="forehand")

    metrics = compute_stroke_metrics(sequence, stroke)

    assert 0 < metrics.elbow_angle_start < 180
    assert 0 < metrics.elbow_angle_impact < 180
    assert metrics.wrist_peak_speed > 0
    assert math.isclose(metrics.backswing_to_impact_seconds, 5 / 30, rel_tol=1e-6)
    assert metrics.center_of_mass_excursion > 0
    assert len(metrics.feature_series["knee_angle"]) == 9


def test_dtw_identical_and_different_series():
    features = {"elbow_angle": [90, 80, 70], "wrist_speed": [0.1, 0.3, 0.2]}

    same = dtw_compare(features, features)
    different = dtw_compare(features, {"elbow_angle": [120, 110, 100], "wrist_speed": [0.1, 0.3, 0.2]})

    assert same.distance == 0.0
    assert same.normalized_distance == 0.0
    assert same.alignment_path == [(0, 0), (1, 1), (2, 2)]
    assert different.feature_distances["elbow_angle"] > 0
    assert different.distance > same.distance


def test_builtin_templates_are_json_and_compare_with_themselves():
    for label in ("forehand", "正手攻", "backhand", "反手攻"):
        template = load_builtin_template(label)
        json.dumps(template, ensure_ascii=False)
        result = dtw_compare(template, template)
        assert template["features"]
        assert result.distance == 0.0


def test_suggestions_are_generated_for_joint_differences():
    features = {"elbow_angle": [90, 90], "knee_angle": [140, 140]}
    comparison = dtw_compare(features, {"elbow_angle": [110, 110], "knee_angle": [120, 120]})

    suggestions = generate_suggestions(None, comparison)

    assert len(suggestions) == 2
    assert any("肘角" in suggestion for suggestion in suggestions)
    assert any("膝角" in suggestion for suggestion in suggestions)


def test_dtw_accepts_stroke_metrics_and_empty_input():
    metrics = compute_stroke_metrics(_pose_sequence(3), Stroke(0, 1, 2, label="forehand"))

    result = dtw_compare(metrics, {"feature_series": metrics.feature_series})
    empty = dtw_compare({}, {})

    assert np.isfinite(result.normalized_distance)
    assert result.distance == 0.0
    assert empty.alignment_path == []


def test_backhand_measures_the_moving_hand_and_ignores_hidden_knee():
    seq = _pose_sequence()
    for frame in seq.frames:
        frame.landmarks[26].visibility = .1
    m = compute_stroke_metrics(seq, Stroke(0, 7, 11, label="backhand"))
    assert math.isclose(m.wrist_peak_speed, .3)
    assert m.knee_angle_impact is None
    assert "knee_angle" not in m.feature_series


def test_aspect_ratio_and_timing_rule():
    seq = _pose_sequence()
    for frame in seq.frames:
        frame.width, frame.height = 640, 320
        frame.landmarks[14] = Landmark(.5, .5)
        frame.landmarks[12] = Landmark(.45, .4)
        frame.landmarks[16] = Landmark(.55, .4)
    m = compute_stroke_metrics(seq, Stroke(0, 1, 11, active_side="right"))
    assert math.isclose(m.elbow_angle_start, 90)
    result = dtw_compare(m, load_builtin_template("forehand"), impact_index=1)
    assert set(result.phase_distances) == {"backswing", "impact", "follow_through"}
    assert any("时长" in s for s in generate_suggestions(m, result))


def test_dtw_is_invariant_to_constant_hip_height_offset():
    a = {"center_of_mass_y": [.5, .45, .5]}
    b = {"center_of_mass_y": [.6, .55, .55, .6]}
    result = dtw_compare(a, b)
    assert result.distance < 1e-10
    assert result.alignment_path[-1] == (2, 3)
