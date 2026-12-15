"""动作特征的 DTW 对比、内置模板和中文建议。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .models import ComparisonResult, StrokeMetrics


_TEMPLATE_ALIASES = {
    "forehand": "forehand.json",
    "forehand_attack": "forehand.json",
    "正手": "forehand.json",
    "正手攻": "forehand.json",
    "backhand": "backhand.json",
    "backhand_attack": "backhand.json",
    "反手": "backhand.json",
    "反手攻": "backhand.json",
}

_TECHNIQUE_ADVICE = {
    "forehand_drive": "引拍时转腰，来球升到合适高度时向前迎击，随挥后及时还原。",
    "forehand_loop": "降重心引拍，蹬地转髋带动前臂，在触球瞬间向前上方加速摩擦。",
    "forehand_flick": "上步靠近短球，肘部留出空间，借前臂和手腕向前上方挑起，击后退回。",
    "forehand_smash": "先用步法找准高球落点，抬拍准备，在高点击球并向前下方压住弧线。",
    "forehand_push": "上步迎短球，适度打开拍面，轻擦球的中下部，控制过网高度和落点。",
    "forehand_serve": "稳定抛球节奏，用转腰带动前臂，在相近的触球点练习不同的摩擦方向。",
    "backhand_drive": "拍放身前，以肘部为支点向前拨出，连续击球时缩短还原路线。",
    "backhand_flick": "上步将肘带到台内，引拍时适度屈腕，触球时用前臂带动手腕向前上方展开。",
    "backhand_loop": "屈膝放低拍头，腹前引拍，由腿和躯干带动前臂向前上方拉起。",
    "backhand_smash": "提前把拍放在身前，缩短引拍，在合适高度用前臂与手腕快速弹击。",
    "backhand_push": "肘放身前，微开拍面迎球，轻擦中下部并收住动作，练习搓短和搓长的力度。",
    "backhand_serve": "抛球后保持肘部位置稳定，触球时用前臂带动手腕，控制第一落点。",
    "chop": "退到来球下落轨迹旁，抬拍引拍，向前下方摩擦，按来球旋转调整拍面。",
    "block": "在身前尽早触球，缩短引拍和随挥，按来球速度与旋转微调拍面。",
    "lob": "退台移动到球后，借腿部伸展向上托送，把弧线和落点送深后迅速还原。",
    "other": "逐帧复看引拍、触球和随挥，确认击球动作后再做针对性练习。",
    "unknown": "复看触球附近的球与手腕位置，优先选择两者清晰可见的片段。",
}


def technique_advice(code: str) -> str:
    """返回本地分类与 API 精判共用的中文训练建议。"""
    return _TECHNIQUE_ADVICE.get(code, _TECHNIQUE_ADVICE["unknown"])


def _feature_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, StrokeMetrics):
        return value.feature_series
    if isinstance(value, dict):
        if isinstance(value.get("features"), dict):
            return value["features"]
        if isinstance(value.get("feature_series"), dict):
            return value["feature_series"]
        return value
    raise TypeError("特征输入必须是 StrokeMetrics 或字典")


# 用训练提示阈值统一 DTW 路径搜索的量纲，报告保留原始单位。
THRESHOLDS = {
    "elbow_angle": 8.0, "shoulder_hip_twist": 8.0, "wrist_speed": 0.15,
    "backswing_to_impact_seconds": 0.08, "center_of_mass_y": 0.04,
    "center_of_mass_excursion": 0.04, "knee_angle": 8.0,
    "trunk_lean": 7, "shoulder_tilt": 6, "stance_width": .06, "center_of_mass_x": .04,
    "ankle_angle": 10, "impact_offset_x": .06, "impact_offset_y": .05, "wrist_angle": 12,
}


def _dtw(first: np.ndarray, second: np.ndarray) -> tuple[float, list[tuple[int, int]]]:
    if len(first) == 0 or len(second) == 0:
        return 0.0, []
    rows, columns = len(first), len(second)
    costs = np.full((rows + 1, columns + 1), np.inf, dtype=float)
    costs[0, 0] = 0.0
    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            local = float(np.linalg.norm(first[row - 1] - second[column - 1]))
            costs[row, column] = local + min(
                costs[row - 1, column],
                costs[row, column - 1],
                costs[row - 1, column - 1],
            )

    path: list[tuple[int, int]] = []
    row, column = rows, columns
    while row > 0 and column > 0:
        path.append((row - 1, column - 1))
        candidates = (
            (costs[row - 1, column - 1], row - 1, column - 1),
            (costs[row - 1, column], row - 1, column),
            (costs[row, column - 1], row, column - 1),
        )
        _, row, column = min(candidates, key=lambda item: item[0])
    while row > 0:
        path.append((row - 1, 0))
        row -= 1
    while column > 0:
        path.append((0, column - 1))
        column -= 1
    path.reverse()
    return float(costs[rows, columns] / max(1, len(path))), path


def dtw_compare(stroke_features: Any, reference_features: Any, *,
                impact_index: int | None = None) -> ComparisonResult:
    """同一拍的各关节共享一条路径，按学员所在阶段汇总平均绝对误差。"""
    first = _feature_mapping(stroke_features)
    second = _feature_mapping(reference_features)
    names = [k for k in first if k in second and np.size(first[k]) and np.size(second[k])]
    if not names:
        return ComparisonResult()

    def matrix(features):
        values = np.column_stack([features[name] for name in names]).astype(float)
        if not np.isfinite(values).all() or values.shape[1] != len(names):
            raise ValueError("DTW 需要有限、等长的一维特征序列")
        for j, name in enumerate(names):
            if name in ("center_of_mass_y", "center_of_mass_x"):
                values[:, j] -= values[0, j]
        return values

    a, b = matrix(first), matrix(second)
    scales = np.array([THRESHOLDS.get(key, 1) for key in names])
    _, path = _dtw(a / scales, b / scales)
    left, right = np.asarray(path).T
    errors = abs(a[left] - b[right])

    def means(rows):
        return dict(zip(names, rows.mean(axis=0).tolist()))

    distances = means(errors)
    phases = {}
    if impact_index is not None:
        for phase, mask in (("backswing", left < impact_index), ("impact", left == impact_index),
                            ("follow_through", left > impact_index)):
            if mask.any():
                phases[phase] = means(errors[mask])
    if isinstance(stroke_features, StrokeMetrics):
        if isinstance(reference_features, StrokeMetrics):
            seconds = reference_features.backswing_to_impact_seconds
        elif "impact_index" in reference_features:
            seconds = reference_features["impact_index"] / reference_features["fps"]
        else:
            seconds = None
        if seconds is not None:
            distances["backswing_to_impact_seconds"] = abs(
                stroke_features.backswing_to_impact_seconds - seconds)
    total = sum(v / THRESHOLDS.get(k, 1) for k, v in distances.items())
    return ComparisonResult(distance=total, normalized_distance=total / len(distances),
                            feature_distances=distances, alignment_path=path, phase_distances=phases)


def load_builtin_template(label: str) -> dict[str, Any]:
    """读取正手攻或反手攻内置 JSON 模板。"""
    normalized = str(label).strip().lower()
    filename = _TEMPLATE_ALIASES.get(normalized)
    if filename is None:
        raise ValueError("未知内置模板，支持 forehand/正手攻 和 backhand/反手攻")
    path = Path(__file__).with_name("templates") / filename
    try:
        with path.open("r", encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError as error:
        raise RuntimeError(f"内置模板文件不存在: {path}") from error


def _comparison_distances(comparison: ComparisonResult | dict[str, Any] | None) -> dict[str, float]:
    if comparison is None:
        return {}
    if isinstance(comparison, ComparisonResult):
        return comparison.feature_distances
    return {str(key): float(value) for key, value in comparison.get("feature_distances", {}).items()}


def generate_suggestions(
    metrics: StrokeMetrics | list[StrokeMetrics] | None,
    comparison: ComparisonResult | dict[str, Any] | None,
) -> list[str]:
    """根据分特征 DTW 差异生成去重后的中文建议。"""
    distances = _comparison_distances(comparison)
    suggestions: list[str] = []
    messages = {
        "trunk_lean": "复看身体前倾幅度，注意保持平衡。",
        "shoulder_tilt": "对照参考动作检查肩线是否过度倾斜。",
        "stance_width": "复看两脚间距和还原步。",
        "center_of_mass_x": "比较髋部横移节奏，注意重心随步法转移。",
        "ankle_angle": "检查持拍侧脚踝屈伸与蹬地时机。",
        "impact_offset_x": "检查手腕与身体的横向间距。",
        "impact_offset_y": "对照参考动作调整击球高度。",
        "wrist_angle": "检查前臂与手腕的衔接，留意拍面稳定性。",
        "elbow_angle": "肘角与标准动作差异较大，注意引拍时保持合理屈肘并在击球前稳定小臂。",
        "shoulder_hip_twist": "肩髋扭转差异较大，练习转腰带动肩线，避免只用手臂完成击球。",
        "wrist_speed": "手腕速度与标准动作差异较大，注意放松手腕并在击球瞬间加速。",
        "backswing_to_impact_seconds": "引拍到击球的时长差异较大，调整引拍节奏并提前准备击球。",
        "center_of_mass_y": "重心起伏与标准动作差异较大，保持躯干稳定并用腿部完成重心转换。",
        "center_of_mass_excursion": "重心起伏与标准动作差异较大，保持躯干稳定并用腿部完成重心转换。",
        "knee_angle": "膝角与标准动作差异较大，击球前保持适度屈膝并用腿部发力。",
    }
    for name, distance in distances.items():
        threshold = THRESHOLDS.get(name, 0.0)
        if math.isfinite(distance) and distance > threshold and name in messages:
            message = messages[name]
            if isinstance(comparison, ComparisonResult) and comparison.phase_distances:
                phases = comparison.phase_distances
                if any(name in values for values in phases.values()):
                    phase = max(phases, key=lambda k: phases[k].get(name, 0))
                    stage = {"backswing": "引拍", "impact": "击球", "follow_through": "随挥"}[phase]
                    message = f"重点复看{stage}阶段。{message}"
            if message not in suggestions:
                suggestions.append(message)

    if isinstance(comparison, ComparisonResult):
        comparison.suggestions = list(suggestions)
    return suggestions


__all__ = ["dtw_compare", "load_builtin_template", "generate_suggestions", "technique_advice"]
