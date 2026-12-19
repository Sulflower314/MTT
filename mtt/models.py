"""MTT 公共数据结构和 MediaPipe 关键点标准。"""

import math
import os
from bisect import bisect_right
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional

Point = tuple[float, float]
Rect = tuple[float, float, float, float]  # 原图像素 x1, y1, x2, y2


def normalize_crop_rect(crop_rect, width: int, height: int) -> tuple[int, int, int, int] | None:
    """校验并规范化原片裁剪框，裁剪宽高按偶数对齐。

    全画幅不需要切片，统一返回 ``None``。裁剪区域至少为 64×64，
    以兼容常用的 yuv420p/NVENC 编码路径。
    """
    if crop_rect is None:
        return None
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("视频宽高必须为正整数")
    if not isinstance(crop_rect, (tuple, list)) or len(crop_rect) != 4:
        raise ValueError("crop_rect 须为 (x1, y1, x2, y2)")
    if any(type(value) is not int for value in crop_rect):
        raise ValueError("crop_rect 坐标必须为整数")
    x1, y1, x2, y2 = crop_rect
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("crop_rect 须满足 0 ≤ x1 < x2 ≤ width、0 ≤ y1 < y2 ≤ height")
    if (x1, y1, x2, y2) == (0, 0, width, height):
        return None
    crop_width = x2 - x1
    crop_height = y2 - y1
    if crop_width < 64 or crop_height < 64:
        raise ValueError("裁剪区域最小为 64×64")
    crop_width -= crop_width % 2
    crop_height -= crop_height % 2
    if crop_width < 64 or crop_height < 64:
        raise ValueError("裁剪区域偶数对齐后最小为 64×64")
    return x1, y1, x1 + crop_width, y1 + crop_height


@dataclass(frozen=True, order=True)
class FrameSpan:
    """原片上的非空半开区间。"""
    start_frame: int
    end_frame: int

    def __post_init__(self):
        if (type(self.start_frame) is not int or type(self.end_frame) is not int
                or not 0 <= self.start_frame < self.end_frame):
            raise ValueError("帧范围须满足 0 ≤ 起点 < 终点，且为整数")

    def __len__(self):
        return self.end_frame - self.start_frame

    def __contains__(self, frame):
        return self.start_frame <= frame < self.end_frame


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    frame_count: int
    width: int
    height: int

    def __post_init__(self):
        if not 0 < self.fps < math.inf or min(self.frame_count, self.width, self.height) <= 0:
            raise ValueError("视频帧率、帧数或尺寸无效")

    @property
    def duration_sec(self):
        return self.frame_count / self.fps


class TimelineMap:
    """仅存片段起点与前缀和，按原片顺序映射，不对跳过的帧插值。"""
    def __init__(self, spans, fps):
        if not 0 < fps < math.inf:
            raise ValueError("帧率须为有限正数")
        self.fps = fps
        self.spans = tuple(spans)
        self._starts = tuple(s.start_frame for s in self.spans)
        offsets = [0]
        end = 0
        for span in self.spans:
            if span.start_frame < end:
                raise ValueError("片段须按时间排序且不能重叠")
            offsets.append(offsets[-1] + len(span))
            end = span.end_frame
        self.offsets = tuple(offsets)
        self.frame_count = offsets[-1]

    def original_to_local(self, frame):
        i = bisect_right(self._starts, frame) - 1
        if i < 0 or frame not in self.spans[i]:
            return None
        return i, frame - self._starts[i]

    def local_to_original(self, segment_index, frame):
        if not 0 <= segment_index < len(self.spans) or not 0 <= frame < len(self.spans[segment_index]):
            raise IndexError("片段或帧号越界")
        return self._starts[segment_index] + frame

    def original_to_compact(self, frame):
        local = self.original_to_local(frame)
        return None if local is None else self.offsets[local[0]] + local[1]

    def compact_to_original(self, frame):
        if not 0 <= frame < self.frame_count:
            raise IndexError("导出帧号越界")
        i = bisect_right(self.offsets, frame) - 1
        return self.local_to_original(i, frame - self.offsets[i])

    def original_to_compact_sec(self, seconds):
        frame = self.original_to_compact(math.floor(seconds * self.fps + 1e-9))
        return None if frame is None else frame / self.fps

    def compact_to_original_sec(self, seconds):
        return self.compact_to_original(math.floor(seconds * self.fps + 1e-9)) / self.fps


@dataclass(frozen=True)
class ClipConfig:
    start_sec: float = 0.0
    end_sec: float | None = None
    preview_sec: float | None = None
    skip_mode: str = "off"
    export_mode: str = "compact"
    scene_mode: str = "all_valid"
    preset: str = "doubles_training"
    selected_rallies: tuple[int, ...] | None = None
    force_keep_spans: tuple[FrameSpan, ...] | None = None
    detect_scene_cuts: bool = True
    min_rally_sec: float = 1.2
    idle_gap_sec: float = 2.0
    pad_before_sec: float = 1.5
    pad_after_sec: float = 1.0
    crop_rect: tuple[int, int, int, int] | None = None

    def __post_init__(self):
        for key, choices in (("skip_mode", ("off", "smart", "fast")),
                             ("export_mode", ("compact", "full")),
                             ("scene_mode", ("all_valid", "primary_only")),
                             ("preset", ("doubles_training", "match", "solo_multiball"))):
            if getattr(self, key) not in choices:
                raise ValueError(f"{key} 仅支持 {', '.join(choices)}")
        times = (self.start_sec, self.min_rally_sec, self.idle_gap_sec, self.pad_before_sec,
                 self.pad_after_sec, self.end_sec, self.preview_sec)
        if any(t is not None and not 0 <= t < math.inf for t in times):
            raise ValueError("时间须为非负有限秒数")
        if self.end_sec is not None and self.end_sec <= self.start_sec:
            raise ValueError("结束时间须晚于开始时间")
        if self.selected_rallies is not None:
            ids = tuple(self.selected_rallies)
            if any(type(i) is not int or i < 1 for i in ids) or len(ids) != len(set(ids)):
                raise ValueError("回合编号须为不同的正整数")
            object.__setattr__(self, "selected_rallies", ids)
        if self.force_keep_spans is not None:
            spans = tuple(s if isinstance(s, FrameSpan) else FrameSpan(*s) for s in self.force_keep_spans)
            object.__setattr__(self, "force_keep_spans", spans)
        if self.crop_rect is not None:
            if not isinstance(self.crop_rect, (tuple, list)) or len(self.crop_rect) != 4:
                raise ValueError("crop_rect 须为 (x1, y1, x2, y2)")
            if any(type(value) is not int for value in self.crop_rect):
                raise ValueError("crop_rect 坐标必须为整数")
            object.__setattr__(self, "crop_rect", tuple(self.crop_rect))

    def frame_span(self, video: VideoInfo) -> FrameSpan:
        # 取时间戳落在 [start_sec, end_sec) 内的所有帧。
        end = video.duration_sec if self.end_sec is None else min(video.duration_sec, self.end_sec)
        start_frame = math.ceil(self.start_sec * video.fps - 1e-9)
        end_frame = min(video.frame_count, math.ceil(end * video.fps - 1e-9))
        if start_frame >= end_frame:
            raise ValueError("所选时间范围内没有视频帧")
        return FrameSpan(start_frame, end_frame)


@dataclass
class SceneSegment:
    scene_id: int
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    kind: str = "playing"
    has_table: bool = False
    table_confidence: float = 0.0
    representative_frame: int = 0
    is_primary: bool = False
    identity_ambiguous: bool = False
    court: "CourtGeometry | None" = None
    stats: dict = field(default_factory=dict)


@dataclass
class RallySegment:
    rally_id: int
    scene_id: int
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    status: str = "confirmed"
    selected: bool = True
    activity_score: float = 0.0
    reason: str = ""
    export_start_sec: float | None = None
    export_end_sec: float | None = None
    kept_spans: list[FrameSpan] = field(default_factory=list)


def skipped_idle_seconds(rallies, fps):
    frames = 0
    for r in rallies:
        if r.status in ("idle", "skipped_idle"):
            count = r.end_frame - r.start_frame
            if not r.selected:
                frames += count
            elif r.kept_spans:
                frames += count - sum(map(len, r.kept_spans))
    return frames / fps


@dataclass
class VideoScanResult:
    video: VideoInfo
    scenes: list[SceneSegment] = field(default_factory=list)
    rallies: list[RallySegment] = field(default_factory=list)
    recommended_preview_frame: int = 0
    recommended_preview_sec: float = 0.0
    kept_ratio: float = 0.0
    skipped_idle_sec: float = 0.0
    warnings: list[str] = field(default_factory=list)
    video_path: str = ""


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
    camera_view: str = ""  # 保留视觉模型的斜视判断，orientation 仍为追踪器主轴
    net_polygon: tuple[Point, ...] = ()


@dataclass
class PlayerClothingProfile:
    """仅在内存保留归一化上衣和下装直方图。"""
    upper: Any = None
    lower: Any = None
    samples: int = 0
    locked: bool = False


@dataclass
class PreviewAnchor:
    """只在本地会话内保存图像与外观，兼容原有三元组解包。"""
    frame_index: int
    scene_id: int
    image: Any
    ids: list[int]
    court: CourtGeometry
    boxes: dict[int, Rect] = field(default_factory=dict)
    centers: dict[int, Point] = field(default_factory=dict)
    clothing: dict[int, PlayerClothingProfile] = field(default_factory=dict)
    positions: dict[int, str] = field(default_factory=dict)
    handedness: dict[int, str] = field(default_factory=dict)

    def __iter__(self):
        return iter((self.image, self.ids, self.court))


@dataclass
class CalibrationKeyframe:
    """生成前用于融合台网和锁定球员的单帧标定记录。"""
    frame_index: int
    time_sec: float
    scene_id: int | None = None
    source: Literal["manual", "local", "api"] = "manual"
    table_polygon: list[Point] = field(default_factory=list)
    net_polygon: list[Point] = field(default_factory=list)
    selected_player_ids: tuple[int, ...] = ()
    player_boxes: dict[int, Rect] = field(default_factory=dict)
    handedness: dict[int, str] = field(default_factory=dict)
    preview_anchor: "PreviewAnchor | None" = None

    def __post_init__(self):
        if type(self.frame_index) is not int or self.frame_index < 0:
            raise ValueError("关键帧号必须为非负整数")
        if not isinstance(self.time_sec, (int, float)) or self.time_sec < 0:
            raise ValueError("关键帧时间必须为非负数")
        if self.source not in ("manual", "local", "api"):
            raise ValueError("关键帧来源仅支持 manual、local、api")
        self.selected_player_ids = tuple(self.selected_player_ids)
        if any(type(player_id) is not int or player_id < 1 for player_id in self.selected_player_ids):
            raise ValueError("选中球员编号必须为正整数")


@dataclass
class ApiCalibrationResult:
    court: CourtGeometry | None = None
    anchor: PreviewAnchor | None = None
    reason: str = ""
    frame_indices: tuple[int, ...] = ()
    vision_unsupported: bool = False


_session_key = ContextVar("mtt_session_key", default="")


@contextmanager
def api_key_scope(key: str):
    """将网页临时密钥限定在本次调用，避免进入配置、缓存和进程环境。"""
    token = _session_key.set(key.strip())
    try:
        yield
    finally:
        _session_key.reset(token)


def infer_model_vision(provider: str, model: str, explicit: bool | None = None) -> bool:
    """根据提供商、模型名与显式覆盖判断模型是否支持图像输入。"""
    if explicit is not None:
        return bool(explicit)
    model_low = (model or "").strip().lower()
    if provider == "deepseek" or model_low.startswith(
            ("deepseek-chat", "deepseek-reasoner", "gpt-3.5", "o1-mini", "codex-auto-review")):
        return False
    return True


@dataclass(frozen=True)
class ApiProviderConfig:
    provider: Literal["openai", "sub2api", "deepseek", "custom"] = "openai"
    base_url: str = ""
    model: str = ""
    api_key_env: str = ""
    vision_capable: bool | None = None

    def __post_init__(self):
        presets = {
            "openai": ("https://api.openai.com/v1", "gpt-4o-mini", "OPENAI_API_KEY"),
            "sub2api": ("", "gpt-6.2-sol", "SUB2API_API_KEY"),
            "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat", "DEEPSEEK_API_KEY"),
            "custom": ("", "", "MTT_API_KEY"),
        }
        if self.provider not in presets:
            raise ValueError("API 提供商须为 openai、sub2api、deepseek 或 custom")
        for name, default in zip(("base_url", "model", "api_key_env"), presets[self.provider]):
            object.__setattr__(self, name, getattr(self, name).strip() or default)

    @property
    def supports_vision(self) -> bool:
        return infer_model_vision(self.provider, self.model, self.vision_capable)

    def get_key(self) -> str:
        return _session_key.get() or os.environ.get(self.api_key_env, "").strip()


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


def default_compute_mode() -> Literal["cpu", "hybrid"]:
    """Return the preferred interactive mode, safely falling back to CPU."""
    try:
        import torch

        return "hybrid" if bool(torch.cuda.is_available()) else "cpu"
    except Exception:
        return "cpu"


@dataclass(frozen=True)
class ProgressUpdate:
    percent: float
    stage: str
    message: str = ""
    current: int = 0
    total: int = 0
    fps: float = 0.0
    eta_sec: float | None = None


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
    api_provider: ApiProviderConfig | None = None
    enable_api_calibration: bool = False
    enable_api_stroke_refiner: bool = False
    # auto selects NVENC, libx264, or the OpenCV fallback during export.
    encoder_preference: Literal["auto", "h264_nvenc", "libx264", "opencv"] = "auto"

    @property
    def api(self) -> ApiProviderConfig:
        return self.api_provider or ApiProviderConfig(
            base_url=self.api_base_url, model=self.api_model, api_key_env=self.api_key_env)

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
            raise ValueError("预览编号须为不同的正整数，数量不能超过人数上限")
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
        if self.encoder_preference not in ("auto", "h264_nvenc", "libx264", "opencv"):
            raise ValueError("视频编码器偏好无效")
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


TECHNIQUES = {
    "forehand_drive": "正手攻球", "forehand_loop": "正手拉弧圈",
    "forehand_flick": "正手挑打", "forehand_smash": "正手扣杀",
    "forehand_push": "正手搓球", "forehand_serve": "正手发球",
    "backhand_drive": "反手快拨/快撕", "backhand_flick": "反手拧拉",
    "backhand_loop": "反手拉弧圈", "backhand_smash": "反手弹击",
    "backhand_push": "反手搓球", "backhand_serve": "反手发球",
    "chop": "削球", "block": "防弧圈/挡球", "lob": "放高球",
    "unknown": "未知", "other": "其他",
}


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
    scene_id: int | None = None
    rally_id: int | None = None
    technique: str = "unknown"
    technique_zh: str = "未知"
    technique_confidence: float = 0.0
    technique_source: str = "local_rules"
    technique_evidence: str = ""
    technique_advice: str = ""
    technique_features: dict = field(default_factory=dict)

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
    clip_summary: dict = field(default_factory=dict)
    scenes: list[SceneSegment] = field(default_factory=list)
    rallies: list[RallySegment] = field(default_factory=list)
    stage_timings: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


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
