"""MTT 乒乓球动作分析程序。"""

from .models import (
    AnalysisReport,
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

__all__ = [
    "analyze_video", "demo", "run_demo", "PoseBackend", "register_pose_backend",
    "AnalysisReport", "BallDetector", "register_ball_detector",
    "BallDiagnostics", "CourtGeometry", "PlayerClothingProfile", "detect_court", "preview_players",
    "BallPoint", "BallTrack", "ComputeConfig", "PlayerReport",
    "ComparisonResult",
    "Landmark",
    "PoseFrame",
    "PoseSequence",
    "Stroke",
    "StrokeMetrics",
]

__version__ = "0.3.0"
