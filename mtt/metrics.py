"""计算单拍的基础生物力学指标。

关键点坐标沿用 :mod:`mtt.models` 的
MediaPipe 顺序，所有角度为度，速度为归一化坐标/秒。
"""

from __future__ import annotations

import math

import numpy as np

from .models import PoseFrame, PoseSequence, Stroke, StrokeMetrics
from .segmentation import active_side


def _landmark(frame: PoseFrame, name: str) -> np.ndarray | None:
    """返回可用关键点坐标，低置信度点按缺失处理。"""
    point = frame.point(name)
    if point is None:
        return None
    return np.array([point.x, point.y])


def _pixel(frame, name):
    xy = _landmark(frame, name)
    if xy is not None and frame.width and frame.height:
        xy *= [frame.width, frame.height]
    return xy


def _angle(first: np.ndarray | None, vertex: np.ndarray | None, last: np.ndarray | None) -> float:
    if first is None or vertex is None or last is None:
        return float("nan")
    first_vector = first - vertex
    last_vector = last - vertex
    first_length = float(np.linalg.norm(first_vector))
    last_length = float(np.linalg.norm(last_vector))
    if first_length == 0.0 or last_length == 0.0:
        return float("nan")
    cosine = float(np.dot(first_vector, last_vector) / (first_length * last_length))
    return math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))


def _line_angle(first: np.ndarray | None, last: np.ndarray | None) -> float:
    if first is None or last is None or np.array_equal(first, last):
        return float("nan")
    return math.degrees(math.atan2(float(last[1] - first[1]), float(last[0] - first[0])))


def _angle_difference(first: float, second: float) -> float:
    if not math.isfinite(first) or not math.isfinite(second):
        return float("nan")
    difference = (first - second + 180.0) % 360.0 - 180.0
    return min(abs(difference), 180 - abs(difference))


def _time_delta(sequence, first_index, second_index):
    delta = sequence.frames[second_index].timestamp - sequence.frames[first_index].timestamp
    return delta if delta > 0 else (second_index - first_index) / sequence.fps


def elbow_angle(frame: PoseFrame, side: str) -> float:
    return _angle(_pixel(frame, f"{side}_shoulder"), _pixel(frame, f"{side}_elbow"),
                  _pixel(frame, f"{side}_wrist"))


def _knee_series(sequence: PoseSequence, indices: list[int], side: str) -> list[float]:
    return [
        _angle(
            _pixel(sequence.frames[index], f"{side}_hip"),
            _pixel(sequence.frames[index], f"{side}_knee"),
            _pixel(sequence.frames[index], f"{side}_ankle"),
        )
        for index in indices
    ]


def _twist_series(sequence: PoseSequence, indices: list[int]) -> list[float]:
    values = []
    for index in indices:
        frame = sequence.frames[index]
        shoulder_angle = _line_angle(_pixel(frame, "left_shoulder"), _pixel(frame, "right_shoulder"))
        hip_angle = _line_angle(_pixel(frame, "left_hip"), _pixel(frame, "right_hip"))
        values.append(_angle_difference(shoulder_angle, hip_angle))
    return values


def _wrist_speed_series(sequence: PoseSequence, indices: list[int], side: str) -> list[float]:
    speeds = [0.0]
    for previous, current in zip(indices, indices[1:]):
        first = _landmark(sequence.frames[previous], f"{side}_wrist")
        second = _landmark(sequence.frames[current], f"{side}_wrist")
        delta_time = _time_delta(sequence, previous, current)
        if first is None or second is None or delta_time <= 0.0:
            speeds.append(float("nan"))
        else:
            speeds.append(float(np.linalg.norm(second - first) / delta_time))
    return speeds


def _center_of_mass_series(sequence: PoseSequence, indices: list[int]) -> list[float]:
    values = []
    for index in indices:
        frame = sequence.frames[index]
        left = _landmark(frame, "left_hip")
        right = _landmark(frame, "right_hip")
        if left is None or right is None:
            values.append(float("nan"))
        else:
            values.append(float((left[1] + right[1]) / 2.0))
    return values


def _interpolate(values):
    # 较长遮挡时整项缺测，避免将不可见关节算作零度。
    valid = np.flatnonzero(np.isfinite(values))
    if len(valid) < .7 * len(values):
        return None
    return np.interp(np.arange(len(values)), valid, np.asarray(values)[valid]).tolist()


def compute_stroke_metrics(sequence: PoseSequence, stroke: Stroke) -> StrokeMetrics:
    """采用连续、从零开始的帧索引，缺失帧由姿态层保留。"""
    if not sequence.frames:
        return StrokeMetrics(label=stroke.label)
    a, p, b = stroke.start_frame, stroke.impact_frame, stroke.end_frame
    if not 0 <= a <= p <= b < len(sequence.frames):
        raise ValueError("击球帧范围无效")
    indices = list(range(a, b + 1))
    side = stroke.active_side or active_side(sequence)
    raw = {
        "elbow_angle": [elbow_angle(sequence.frames[i], side) for i in indices],
        "knee_angle": _knee_series(sequence, indices, side),
        "shoulder_hip_twist": _twist_series(sequence, indices),
        "wrist_speed": _wrist_speed_series(sequence, indices, side),
        "center_of_mass_y": _center_of_mass_series(sequence, indices),
    }
    features = {k: v for k, values in raw.items() if (v := _interpolate(values))}
    elbow = features.get("elbow_angle")
    knee = features.get("knee_angle")
    twist = features.get("shoulder_hip_twist")
    center = features.get("center_of_mass_y")
    return StrokeMetrics(
        label=stroke.label,
        elbow_angle_start=elbow[0] if elbow else None,
        elbow_angle_impact=elbow[p-a] if elbow else None,
        elbow_angle_range=max(elbow) - min(elbow) if elbow else None,
        shoulder_hip_twist=max(twist) if twist else None,
        wrist_peak_speed=max(features["wrist_speed"]) if "wrist_speed" in features else None,
        backswing_to_impact_seconds=_time_delta(sequence, a, p),
        center_of_mass_excursion=max(center) - min(center) if center else None,
        knee_angle_start=knee[0] if knee else None,
        knee_angle_impact=knee[p-a] if knee else None,
        knee_angle_range=max(knee) - min(knee) if knee else None,
        feature_series=features,
    )


__all__ = ["compute_stroke_metrics", "elbow_angle"]
