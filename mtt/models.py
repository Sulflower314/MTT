"""MTT 公共数据结构和 MediaPipe 关键点标准。"""

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional

Point = tuple[float, float]
Rect = tuple[float, float, float, float]  # 原图像素 x1, y1, x2, y2


@dataclass
class CourtGeometry:
    width: int
    height: int
    table_polygon: tuple[Point, ...] = ()
    table_bbox: Rect | None = None
    table_y: float | None = None
    net_x: float | None = None
    net_top_y: float | None = None
    net_posts: tuple[Point, ...] = ()  # 两根网柱顶点
    confidence: float = 0.0
    orientation: Literal["side", "end"] = "side"
    player_zones: tuple[Rect, ...] = ()
    ball_envelope: Rect | None = None
    source: str = "fallback"


@dataclass
class PlayerClothingProfile:
    """仅在内存保留归一化上衣和下装直方图。"""
    upper: Any = None
    lower: Any = None
    samples: int = 0
    locked: bool = False


@dataclass
class BallDiagnostics:
    total_frames: int = 0
    detected_frames: int = 0
    envelope_rejected: int = 0
    static_rejected: int = 0
    body_rejected: int = 0
    action_rejected: int = 0
    roi_recovered: int = 0

    @property
    def detection_rate(self) -> float:
        return self.detected_frames / self.total_frames if self.total_frames else 0.0


@dataclass(frozen=True)
class ComputeConfig:
    mode: Literal["cpu", "gpu", "api", "hybrid"] = "cpu"
    pose_device: Literal["auto", "cpu", "gpu"] = "auto"
    ball_device: Literal["auto", "cpu", "gpu"] = "auto"
    gpu_backend: str = "yolo_pose_gpu"
    gpu_weights: str | None = None
    enable_api_coach: bool = True
    api_base_url: str = "https://api.openai.com/v1"
    api_model: str = "gpt-4o-mini"
    api_key_env: str = "OPENAI_API_KEY"
    batch_size: int = 16
    use_fp16: bool = True
    use_pipeline: bool = True
    ball_backend: str = "auto"
    ball_weights: str | None = None
    # None 让内置 GPU 后端按本地优先级选权重，自定义工厂仍可无参调用。
    pose_imgsz: int = 960
    pose_conf: float = 0.35
    ball_imgsz: int = 1280
    ball_conf: float = 0.15
    smooth_landmarks: bool = True
    refine_pose: bool = False
    max_players: int = 2
    court_roi: Rect | None = None
    ball_roi_zoom: bool = True
    preview_ids: tuple[int, ...] = ()

    def __post_init__(self):
        for size in (self.pose_imgsz, self.ball_imgsz):
            if type(size) is not int or size < 32:
                raise ValueError("推理尺寸必须是至少 32 的整数")
        for conf in (self.pose_conf, self.ball_conf):
            if not 0 <= conf <= 1:
                raise ValueError("检测置信度必须在 0 到 1 之间")
        if type(self.max_players) is not int or self.max_players < 1:
            raise ValueError("max_players 必须为正整数")
        if (any(type(i) is not int or i < 1 for i in self.preview_ids)
                or len(set(self.preview_ids)) != len(self.preview_ids)
                or len(self.preview_ids) > self.max_players):
            raise ValueError("首帧编号须为不同的正整数，数量不能超过人数上限")
        if self.court_roi is not None:
            x1, y1, x2, y2 = self.court_roi
            if not (0 <= x1 < x2 < math.inf and 0 <= y1 < y2 < math.inf):
                raise ValueError("球台区域须按左上、右下填写有效像素坐标")
        if type(self.batch_size) is not int or not 1 <= self.batch_size <= 64:
            raise ValueError("batch_size 必须为 1 到 64 的整数")
        if self.ball_backend != "auto":
            from .ball import ball_backend_names
            if self.ball_backend not in ball_backend_names():
                raise ValueError(f"未注册的球检测后端：{self.ball_backend}")
        if self.mode not in ("cpu", "gpu", "api", "hybrid"):
            raise ValueError("计算模式无效")
        for device in (self.pose_device, self.ball_device):
            if device not in ("auto", "cpu", "gpu"):
                raise ValueError("设备仅支持 auto、cpu、gpu")
            if device == "gpu" and self.mode in ("cpu", "api"):
                raise ValueError("指定 GPU 设备请使用 gpu 或 hybrid 模式")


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
    raw_impact_frame: int | None = None
    impact_source: str = "wrist_peak"

    def __post_init__(self):
        if self.raw_impact_frame is None:
            self.raw_impact_frame = self.impact_frame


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
    trunk_lean: float | None = None
    shoulder_tilt: float | None = None
    stance_width: float | None = None
    lateral_excursion: float | None = None
    ankle_angle: float | None = None
    impact_offset_x: float | None = None
    impact_offset_y: float | None = None
    wrist_angle: float | None = None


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
class BallPoint:
    frame_index: int
    x: float
    y: float
    predicted: bool = False
    speed_px_s: float | None = None


@dataclass
class BallTrack:
    points: list[BallPoint] = field(default_factory=list)
    crossings: list[dict] = field(default_factory=list)
    bounces: list[int] = field(default_factory=list)
    turns: list[int] = field(default_factory=list)
    contacts: dict[int, int] = field(default_factory=dict)
    speed_px_s: float | None = None
    speed_m_s: float | None = None
    spin: str = "unknown"
    spin_reason: str = "连续观测不足"
    calibration: dict = field(default_factory=dict)
    diagnostics: BallDiagnostics = field(default_factory=BallDiagnostics)


@dataclass
class PlayerReport:
    player_id: int
    fps: float
    frame_count: int
    strokes: list[Stroke]
    metrics: list[StrokeMetrics]
    comparison: ComparisonResult | None
    comparisons: list[ComparisonResult | None]
    metadata: dict = field(default_factory=dict)
    output_files: dict[str, str] = field(default_factory=dict)
    coach: str = ""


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
    players: list[PlayerReport] = field(default_factory=list)
    ball: BallTrack | None = None
    court: CourtGeometry | None = None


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
