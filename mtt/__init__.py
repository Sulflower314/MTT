"""MTT 乒乓球动作分析程序。"""

from .models import (
    ApiCalibrationResult, ApiProviderConfig, TECHNIQUES, api_key_scope, infer_model_vision,
    AnalysisReport,
    CalibrationKeyframe, ClipConfig, FrameSpan, PreviewAnchor, RallySegment, SceneSegment, TimelineMap,
    VideoInfo, VideoScanResult,
    BallDiagnostics, CourtGeometry, PlayerClothingProfile, ProgressUpdate, default_compute_mode,
    normalize_crop_rect,
    BallPoint, BallTrack, ComputeConfig, PlayerReport,
    ComparisonResult,
    Landmark,
    PoseFrame,
    PoseSequence,
    Stroke,
    StrokeMetrics,
)

from .ball import BallDetector, register_ball_detector
from .pipeline import analyze_video, demo, run_demo
from .pose import PoseBackend, register_pose_backend
from .court import detect_court
from .api_calibration import calibrate_scene, probe_api_provider
from .taxonomy import classify_strokes
from .tracker import preview_players
from .rally import format_timecode, parse_timecode, scan_video_segments
from .video import (probe_video, read_frame_at, read_frames_at, read_video_range, read_video_spans,
                    sample_video)

__all__ = [
    "ApiCalibrationResult", "ApiProviderConfig", "TECHNIQUES", "api_key_scope", "infer_model_vision",
    "calibrate_scene", "probe_api_provider", "classify_strokes",
    "analyze_video", "demo", "run_demo", "PoseBackend", "register_pose_backend",
    "AnalysisReport", "BallDetector", "register_ball_detector",
    "CalibrationKeyframe", "ClipConfig", "FrameSpan", "TimelineMap", "SceneSegment", "RallySegment",
    "VideoInfo", "VideoScanResult", "PreviewAnchor",
    "probe_video", "read_frame_at", "read_frames_at", "read_video_range", "read_video_spans", "sample_video",
    "parse_timecode", "format_timecode", "scan_video_segments",
    "BallDiagnostics", "CourtGeometry", "PlayerClothingProfile", "ProgressUpdate", "default_compute_mode", "normalize_crop_rect", "detect_court", "preview_players",
    "BallPoint", "BallTrack", "ComputeConfig", "PlayerReport",
    "ComparisonResult",
    "Landmark",
    "PoseFrame",
    "PoseSequence",
    "Stroke",
    "StrokeMetrics",
]

__version__ = "0.6.0"
