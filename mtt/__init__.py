"""MTT 乒乓球动作分析程序。"""

from .models import (
    AnalysisReport,
    ComparisonResult,
    Landmark,
    PoseFrame,
    PoseSequence,
    Stroke,
    StrokeMetrics,
)

from .pipeline import analyze_video, demo, run_demo
from .pose import PoseBackend, register_pose_backend

__all__ = [
    "analyze_video", "demo", "run_demo", "PoseBackend", "register_pose_backend",
    "AnalysisReport",
    "ComparisonResult",
    "Landmark",
    "PoseFrame",
    "PoseSequence",
    "Stroke",
    "StrokeMetrics",
]

__version__ = "0.1.0"
