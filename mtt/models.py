"""MTT 公共数据结构和 MediaPipe 关键点标准。"""

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Optional


MEDIAPIPE_LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer", "left_ear",
    "right_ear", "mouth_left", "mouth_right", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist",
    "right_wrist", "left_pinky", "right_pinky", "left_index",
    "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
]
LANDMARK_INDEX = {name: index for index, name in enumerate(MEDIAPIPE_LANDMARK_NAMES)}


@dataclass
class Landmark:
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


@dataclass
class PoseFrame:
    frame_index: int
    timestamp: float
    landmarks: list[Landmark]
    width: int = 0
    height: int = 0

    def point(self, name: str) -> Landmark | None:
        index = LANDMARK_INDEX[name]
        if index < len(self.landmarks):
            p = self.landmarks[index]
            if p.visibility >= 0.5 and math.isfinite(p.x) and math.isfinite(p.y):
                return p
        return None


@dataclass
class PoseSequence:
    frames: list[PoseFrame]
    fps: float = 30.0
    width: int = 0
    height: int = 0

    @property
    def duration(self) -> float:
        return len(self.frames) / self.fps if self.fps > 0 else 0.0


@dataclass
class Stroke:
    start_frame: int
    impact_frame: int
    end_frame: int
    phases: dict[str, tuple[int, int]] = field(default_factory=dict)
    label: str = "other"
    confidence: float | None = None
    active_side: str = ""


@dataclass
class StrokeMetrics:
    stroke_index: int = 0
    label: str = "other"
    elbow_angle_start: float | None = None
    elbow_angle_impact: float | None = None
    elbow_angle_range: float | None = None
    shoulder_hip_twist: float | None = None
    wrist_peak_speed: float | None = None
    backswing_to_impact_seconds: float = 0.0
    center_of_mass_excursion: float | None = None
    knee_angle_start: float | None = None
    knee_angle_impact: float | None = None
    knee_angle_range: float | None = None
    feature_series: dict[str, list[float]] = field(default_factory=dict)


@dataclass
class ComparisonResult:
    distance: float = 0.0
    normalized_distance: float = 0.0
    feature_distances: dict[str, float] = field(default_factory=dict)
    alignment_path: list[tuple[int, int]] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    reference: str = ""
    phase_distances: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass
class AnalysisReport:
    input_video: str
    fps: float
    frame_count: int
    strokes: list[Stroke] = field(default_factory=list)
    metrics: list[StrokeMetrics] = field(default_factory=list)
    comparison: Optional[ComparisonResult] = None
    output_files: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    comparisons: list[Optional[ComparisonResult]] = field(default_factory=list)


def dataclass_to_dict(value: Any) -> Any:
    """将嵌套 dataclass 转成可 JSON 序列化的普通对象。"""
    if hasattr(value, "__dataclass_fields__"):
        return {key: dataclass_to_dict(item) for key, item in asdict(value).items()}
    if isinstance(value, list):
        return [dataclass_to_dict(item) for item in value]
    if isinstance(value, dict):
        return {str(key): dataclass_to_dict(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [dataclass_to_dict(item) for item in value]
    return value
