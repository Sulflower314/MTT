"""可注册的多人姿态后端。视频内部时间以秒计，后端接收毫秒。"""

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
    def estimate(self, frame_bgr: np.ndarray, timestamp_ms: int) -> PoseFrame | list[PoseFrame] | None: ...
    def close(self) -> None: ...


class MediaPipePoseBackend:
    def __init__(self, model_path=DEFAULT_MODEL, min_pose_detection_confidence=0.5,
                 min_pose_presence_confidence=0.5, min_tracking_confidence=0.5, num_poses=1):
        from mediapipe.tasks.python import BaseOptions, vision

        path = Path(model_path)
        if not path.is_file():
            raise RuntimeError(f"找不到本地姿态模型：{path}")
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=path.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=num_poses,
            min_pose_detection_confidence=min_pose_detection_confidence,
            min_pose_presence_confidence=min_pose_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.detector = vision.PoseLandmarker.create_from_options(options)
        self.index = -1
        self.multi = num_poses > 1

    def estimate(self, frame_bgr, timestamp_ms):
        import mediapipe as mp

        self.index += 1
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        result = self.detector.detect_for_video(image, timestamp_ms)
        if not result.pose_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        poses = []
        for landmarks in result.pose_landmarks:
            points = [Landmark(p.x, p.y, p.z, p.visibility if p.visibility is not None else 1.0)
                      for p in landmarks]
            poses.append(PoseFrame(self.index, timestamp_ms / 1000, points, w, h))
        return poses if self.multi else poses[0]

    def close(self):
        self.detector.close()


_BACKENDS: dict[str, Callable[..., PoseBackend]] = {}


def register_pose_backend(name: str, factory: Callable[..., PoseBackend]) -> None:
    if not name.strip() or not callable(factory):
        raise ValueError("请提供后端名称和工厂函数")
    _BACKENDS[name] = factory


register_pose_backend("mediapipe", MediaPipePoseBackend)


class YoloPoseGPU:
    def __init__(self, weights=None, num_poses=4):
        if not weights or not Path(weights).is_file():
            raise RuntimeError("请通过 gpu_weights 指定本地 YOLO Pose .pt 权重")
        from ultralytics import YOLO

        self.model = YOLO(str(weights), task="pose")
        self.limit = num_poses

    def estimate(self, frame_bgr, timestamp_ms):
        result = self.model.predict(frame_bgr, device=0, max_det=self.limit, verbose=False)[0]
        poses = []
        if result.keypoints is None:
            return poses
        h, w = frame_bgr.shape[:2]
        mapping = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
        for row in result.keypoints.data.cpu().numpy():
            if row.shape != (17, 3):
                raise RuntimeError("权重需要 COCO 17 点姿态输出")
            points = [Landmark(0, 0, visibility=0) for _ in range(33)]
            for k, (x, y, score) in zip(mapping, row):
                points[k] = Landmark(float(x/w), float(y/h), visibility=float(score))
            poses.append(PoseFrame(0, timestamp_ms/1000, points, w, h))
        return poses

    def close(self):
        self.model = None


register_pose_backend("yolo_pose_gpu", YoloPoseGPU)


def gpu_status():
    from importlib.util import find_spec

    status = {"torch": False, "ultralytics": False, "cuda": False,
              "onnxruntime": False, "onnx_cuda": False}
    try:
        status["ultralytics"] = find_spec("ultralytics") is not None
        import torch
        status["torch"] = True
        status["cuda"] = bool(torch.cuda.is_available())
    except (ImportError, RuntimeError, ValueError, OSError):
        pass
    try:
        import onnxruntime
        status["onnxruntime"] = True
        status["onnx_cuda"] = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
    except (ImportError, RuntimeError, OSError):
        pass
    return status


def extract_players(video_path, backend="mediapipe", *, enable_reid=False, face_hook=None,
                    **options):
    from .tracker import PlayerTracker, stable_sequences

    if backend not in _BACKENDS:
        raise ValueError(f"未注册的姿态后端：{backend}")
    fps = video_fps(video_path)
    tracker = PlayerTracker(fps, enable_reid, face_hook)
    history = []
    last_ms = -1
    if backend == "mediapipe":
        options.setdefault("num_poses", 4)
    with closing(_BACKENDS[backend](**options)) as estimator:
        for index, seconds, image in read_video(video_path):
            last_ms = max(last_ms + 1, round(seconds * 1000))
            result = estimator.estimate(image, last_ms)
            poses = [result] if isinstance(result, PoseFrame) else result or []
            if any(len(pose.landmarks) != 33 for pose in poses):
                raise ValueError("姿态后端每人必须返回 33 个关键点")
            h, w = image.shape[:2]
            frames = [PoseFrame(index, seconds, p.landmarks, w, h) for p in poses]
            history.append(tracker.update(index, frames, image))
    sequences = stable_sequences(history, fps, w, h)
    if not sequences:
        empty = [PoseFrame(i, i/fps, [], w, h) for i in range(len(history))]
        return {0: PoseSequence(empty, fps, w, h)}
    return sequences


def extract_pose_sequence(video_path, backend="mediapipe", **options) -> PoseSequence:
    return next(iter(extract_players(video_path, backend, **options).values()))


def scheduled_poses(path, config, backend, info, **options):
    use_gpu = config.mode in ("gpu", "hybrid") and config.pose_device != "cpu"
    if use_gpu:
        status = info.setdefault("gpu_status", gpu_status())
        name = config.gpu_backend
        try:
            if name == "yolo_pose_gpu" and not (status["cuda"] and status["ultralytics"]):
                raise RuntimeError("请安装 CUDA 版 torch 和 ultralytics，检查 CUDA 驱动并提供本地姿态权重")
            gpu_options = dict(options)
            if config.gpu_weights:
                gpu_options["weights"] = config.gpu_weights
            sequences = extract_players(path, name, **gpu_options)
            info.update(backend=name, pose_device="gpu")
            return sequences
        except Exception as exc:
            if config.mode == "gpu":
                raise RuntimeError(f"GPU 姿态后端 {name} 不可用：{exc}") from exc
            info["pose_fallback"] = f"{name} 不可用，回退 CPU：{exc}"
    info.update(backend=backend, pose_device="cpu")
    return extract_players(path, backend, **options)
