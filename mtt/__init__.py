"""MTT 乒乓球动作分析程序。"""

from .models import (
    AnalysisReport,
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

__all__ = [
    "analyze_video", "demo", "run_demo", "PoseBackend", "register_pose_backend",
    "AnalysisReport", "BallDetector", "register_ball_detector",
    "BallPoint", "BallTrack", "ComputeConfig", "PlayerReport",
    "ComparisonResult",
    "Landmark",
    "PoseFrame",
    "PoseSequence",
    "Stroke",
    "StrokeMetrics",
]

__version__ = "0.2.0"
