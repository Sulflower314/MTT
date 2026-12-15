"""MTT 乒乓球动作分析程序。"""

from .models import (
    AnalysisReport,
    ClipConfig, FrameSpan, PreviewAnchor, RallySegment, SceneSegment, TimelineMap,
    VideoInfo, VideoScanResult,
    BallDiagnostics, CourtGeometry, PlayerClothingProfile,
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
from .tracker import preview_players
from .rally import format_timecode, parse_timecode, scan_video_segments
from .video import probe_video, read_frame_at, read_video_range, read_video_spans, sample_video

__all__ = [
    "analyze_video", "demo", "run_demo", "PoseBackend", "register_pose_backend",
    "AnalysisReport", "BallDetector", "register_ball_detector",
    "ClipConfig", "FrameSpan", "TimelineMap", "SceneSegment", "RallySegment",
    "VideoInfo", "VideoScanResult", "PreviewAnchor",
    "probe_video", "read_frame_at", "read_video_range", "read_video_spans", "sample_video",
    "parse_timecode", "format_timecode", "scan_video_segments",
    "BallDiagnostics", "CourtGeometry", "PlayerClothingProfile", "detect_court", "preview_players",
    "BallPoint", "BallTrack", "ComputeConfig", "PlayerReport",
    "ComparisonResult",
    "Landmark",
    "PoseFrame",
    "PoseSequence",
    "Stroke",
    "StrokeMetrics",
]

__version__ = "0.4.0"
