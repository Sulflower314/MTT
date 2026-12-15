"""可注册的单人姿态后端。视频内部时间以秒计，后端接收毫秒。"""

from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .models import Landmark, PoseFrame, PoseSequence
from .video import read_video, video_fps

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models/pose_landmarker_full.task"


class PoseBackend(Protocol):
    def estimate(self, frame_bgr: np.ndarray, timestamp_ms: int) -> PoseFrame | None: ...
    def close(self) -> None: ...


class MediaPipePoseBackend:
    def __init__(self, model_path=DEFAULT_MODEL, min_pose_detection_confidence=0.5,
                 min_pose_presence_confidence=0.5, min_tracking_confidence=0.5):
        from mediapipe.tasks.python import BaseOptions, vision

        path = Path(model_path)
        if not path.is_file():
            raise RuntimeError(f"找不到本地姿态模型：{path}")
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=path.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_pose_detection_confidence,
            min_pose_presence_confidence=min_pose_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.detector = vision.PoseLandmarker.create_from_options(options)
        self.index = -1

    def estimate(self, frame_bgr, timestamp_ms):
        import mediapipe as mp

        self.index += 1
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        result = self.detector.detect_for_video(image, timestamp_ms)
        if not result.pose_landmarks:
            return None
        points = [Landmark(p.x, p.y, p.z, p.visibility if p.visibility is not None else 1.0)
                  for p in result.pose_landmarks[0]]
        h, w = frame_bgr.shape[:2]
        return PoseFrame(self.index, timestamp_ms / 1000, points, w, h)

    def close(self):
        self.detector.close()


_BACKENDS: dict[str, Callable[..., PoseBackend]] = {}


def register_pose_backend(name: str, factory: Callable[..., PoseBackend]) -> None:
    if not name.strip() or not callable(factory):
        raise ValueError("请提供后端名称和工厂函数")
    _BACKENDS[name] = factory


register_pose_backend("mediapipe", MediaPipePoseBackend)


def extract_pose_sequence(video_path, backend="mediapipe", **options) -> PoseSequence:
    if backend not in _BACKENDS:
        raise ValueError(f"未注册的姿态后端：{backend}")
    fps = video_fps(video_path)
    frames = []
    last_ms = -1
    with closing(_BACKENDS[backend](**options)) as estimator:
        for index, seconds, image in read_video(video_path):
            last_ms = max(last_ms + 1, round(seconds * 1000))
            pose = estimator.estimate(image, last_ms)
            if pose is not None and len(pose.landmarks) != 33:
                raise ValueError("姿态后端必须返回 33 个关键点或 None")
            h, w = image.shape[:2]
            # 空帧也占一个时间位置，避免后续标注和原视频错位。
            frames.append(PoseFrame(index, seconds, pose.landmarks if pose else [], w, h))
    return PoseSequence(frames, fps, frames[0].width, frames[0].height)
