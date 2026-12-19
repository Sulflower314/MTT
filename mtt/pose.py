"""可注册的多人姿态后端。视频内部时间以秒计，后端接收毫秒。"""

from collections.abc import Callable
from contextlib import ExitStack, closing, contextmanager
from dataclasses import replace
from itertools import islice
from math import ceil, floor, isfinite
from pathlib import Path
from time import perf_counter
from typing import Protocol

import cv2
import numpy as np

from .ball import BallTracker, create_detector
from .models import ComputeConfig, CourtGeometry, Landmark, PoseFrame, PoseSequence, ProgressUpdate
from .runtime import load_yolo, predict_yolo, run_pipeline
from .video import read_video, video_fps

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models/pose_landmarker_full.task"


class PoseBackend(Protocol):
    def estimate(self, frame_bgr: np.ndarray, timestamp_ms: int) -> PoseFrame | list[PoseFrame] | None: ...
    def close(self) -> None: ...


class BatchPoseBackend(PoseBackend, Protocol):
    def estimate_batch(self, frames_bgr: list[np.ndarray], timestamps_ms: list[int]
                       ) -> list[PoseFrame | list[PoseFrame] | None]: ...


class MediaPipePoseBackend:
    def __init__(self, model_path=DEFAULT_MODEL, min_pose_detection_confidence=0.5,
                 min_pose_presence_confidence=0.5, min_tracking_confidence=0.5, num_poses=1,
                 *, image_mode=False):
        from mediapipe.tasks.python import BaseOptions, vision

        path = Path(model_path)
        if not path.is_file():
            raise RuntimeError(f"找不到本地姿态模型：{path}")
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=path.read_bytes()),
            running_mode=vision.RunningMode.IMAGE if image_mode else vision.RunningMode.VIDEO,
            num_poses=num_poses,
            min_pose_detection_confidence=min_pose_detection_confidence,
            min_pose_presence_confidence=min_pose_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.detector = vision.PoseLandmarker.create_from_options(options)
        self.index = -1
        self.multi = num_poses > 1
        self.image_mode = image_mode

    def estimate(self, frame_bgr, timestamp_ms):
        import mediapipe as mp

        self.index += 1
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        result = (self.detector.detect(image) if self.image_mode
                  else self.detector.detect_for_video(image, timestamp_ms))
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


DEFAULT_GPU_MODEL = DEFAULT_MODEL.with_name("yolo11m-pose.pt")
PREFERRED_GPU_MODEL = DEFAULT_MODEL.with_name("yolo11l-pose.pt")


def _load_pose_weights(weights):
    if weights is not None:
        path = Path(weights)
        if path.suffix.lower() != ".pt" or not path.is_file():
            raise RuntimeError(f"请通过 gpu_weights 指定本地 YOLO Pose .pt 权重：{path}")
        return load_yolo(path, "pose")

    errors = []
    last_error = None
    for path in (PREFERRED_GPU_MODEL, DEFAULT_GPU_MODEL):
        if not path.is_file():
            continue
        try:
            return load_yolo(path, "pose")
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
            last_error = exc
    if errors:
        raise RuntimeError("本地 YOLO Pose 权重加载失败：" + "；".join(errors)) from last_error
    raise RuntimeError(f"请通过 gpu_weights 指定本地 YOLO Pose .pt 权重："
                       f"{PREFERRED_GPU_MODEL} 或 {DEFAULT_GPU_MODEL}")


class YoloPoseGPU:
    def __init__(self, weights=None, num_poses=4, use_fp16=True, *, imgsz=None, conf=None):
        self.model = _load_pose_weights(weights)
        self.fp16_active = use_fp16
        self.limit = num_poses
        self.predict_options = {}
        if imgsz is not None:
            self.predict_options["imgsz"] = imgsz
        if conf is not None:
            self.predict_options["conf"] = conf
        self.index = 0

    def estimate(self, frame_bgr, timestamp_ms):
        return self.estimate_batch([frame_bgr], [timestamp_ms])[0]

    def estimate_batch(self, frames_bgr, timestamps_ms):
        if len(frames_bgr) != len(timestamps_ms):
            raise ValueError("时间戳与帧数不一致")
        if not frames_bgr:
            return []
        results = predict_yolo(self.model, frames_bgr, self.fp16_active,
                               max_det=self.limit, **self.predict_options)
        if hasattr(self.model, "predictor"):
            self.fp16_active = bool(self.model.predictor.model.fp16)
        frames = [self._poses(self.index+i, image, ms, result)
                  for i, (image, ms, result) in enumerate(zip(frames_bgr, timestamps_ms, results, strict=True))]
        self.index += len(frames)
        return frames

    def _poses(self, index, frame_bgr, timestamp_ms, result):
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
            poses.append(PoseFrame(index, timestamp_ms/1000, points, w, h))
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
        if status["cuda"]:
            status["gpu_name"] = torch.cuda.get_device_name(0)
    except (ImportError, RuntimeError, ValueError, OSError):
        pass
    try:
        import onnxruntime
        status["onnxruntime"] = True
        status["onnx_cuda"] = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
    except (ImportError, RuntimeError, OSError):
        pass
    return status


class _PoseFailure(RuntimeError):
    pass


class _BallFailure(RuntimeError):
    pass


@contextmanager
def _backend_errors(kind):
    # 只对后端错误重试，解码、标定、关联异常原样上报。
    try:
        yield
    except Exception as exc:
        raise kind(str(exc)) from exc


def _clip_frames(path, span, fps, crop_rect=None):
    from .video import read_video_range

    frames = (read_video_range(path, span.start_frame, span.end_frame) if crop_rect is None else
              read_video_range(path, span.start_frame, span.end_frame, crop_rect=crop_rect))
    with closing(frames) as source:
        for index, _, image in source:
            local = index - span.start_frame
            yield local, local / fps, image


def _batches(path, size, span=None, fps=None, crop_rect=None):
    frames = (read_video(path) if span is None and crop_rect is None else
              read_video(path, crop_rect=crop_rect) if span is None else
              _clip_frames(path, span, fps, crop_rect))
    with closing(frames) as source:
        while batch := list(islice(source, size)):
            yield batch


def _detect(detector, images):
    with _backend_errors(_BallFailure):
        method = getattr(detector, "detect_batch", None)
        result = list(method(images)) if method else [detector.detect(image) for image in images]
        if len(result) != len(images):
            raise ValueError("球检测批次结果数与帧数不一致")
        return result


def _stream(path, estimator, detector, config, info, table, enable_reid, face_hook, court,
            frame_span=None, tracking_context=None, progress_callback=None, crop_rect=None):
    from .tracker import PlayerTracker, stable_sequences

    started = perf_counter()
    fps = video_fps(path)
    total_frames = len(frame_span) if frame_span is not None and progress_callback is not None else 0
    if progress_callback is not None and not total_frames:
        try:
            from .video import probe_video
            total_frames = probe_video(path).frame_count
        except Exception:
            total_frames = 0
    tracker = (PlayerTracker(fps, enable_reid, face_hook, court=court) if court is not None
               else PlayerTracker(fps, enable_reid, face_hook))
    ball = BallTracker(fps, table) if detector is not None else None
    history = []
    last_ms = -1
    elapsed = 0
    width = height = 0
    estimate_batch = getattr(estimator, "estimate_batch", None)
    size = config.batch_size if estimate_batch or hasattr(detector, "detect_batch") else 1
    info["batch_size"] = 0

    if progress_callback is not None:
        progress_callback(ProgressUpdate(0.0, "GPU/CPU 姿态估计与球路追踪", "开始处理帧", 0,
                                         total_frames, 0.0, None))

    def infer(batch):
        nonlocal last_ms, elapsed
        images, times = [], []
        for _, seconds, image in batch:
            images.append(image)
            last_ms = max(last_ms + 1, round(seconds * 1000))
            times.append(last_ms)
        info["batch_size"] = max(info["batch_size"], len(batch))
        start = perf_counter()
        with _backend_errors(_PoseFailure):
            if estimate_batch:
                poses = list(estimate_batch(images, times))
            else:
                poses = [estimator.estimate(im, ms) for im, ms in zip(images, times)]
            if len(poses) != len(images):
                raise ValueError("姿态批次结果数与帧数不一致")
        elapsed += perf_counter() - start
        candidates = _detect(detector, images) if info["ball_device"] == "gpu" else None
        return batch, poses, candidates

    def consume(item):
        nonlocal width, height
        batch, results, candidates = item
        if ball and candidates is None:
            candidates = _detect(detector, [row[2] for row in batch])
        for j, ((index, seconds, image), result) in enumerate(zip(batch, results)):
            if index != len(history):
                raise RuntimeError("视频帧号不连续")
            poses = [result] if isinstance(result, PoseFrame) else result or []
            if any(len(pose.landmarks) != 33 for pose in poses):
                raise _PoseFailure("姿态后端每人必须返回 33 个关键点")
            height, width = image.shape[:2]
            frames = [PoseFrame(index, seconds, p.landmarks, width, height) for p in poses]
            history.append(tracker.update(index, frames, image))
            if ball:
                ball.update(index, image, candidates[j])
        if progress_callback is not None:
            current = len(history)
            elapsed_now = max(perf_counter() - started, 1e-9)
            current_fps = current / elapsed_now
            eta = ((total_frames - current) / current_fps
                   if total_frames and current_fps > 0 else None)
            percent = (100.0 * current / total_frames if total_frames else 0.0)
            progress_callback(ProgressUpdate(min(100.0, max(0.0, percent)),
                                             "GPU/CPU 姿态估计与球路追踪",
                                             f"已处理 {current} / {total_frames} 帧" if total_frames
                                             else f"已处理 {current} 帧",
                                             current, total_frames, current_fps, eta))

    run_pipeline(_batches(path, size, frame_span, fps, crop_rect), infer, consume, config.use_pipeline)
    if frame_span is not None and len(history) != len(frame_span):
        raise RuntimeError("选区解码不完整，请检查源视频或缩短范围")
    info.update(pose_seconds=elapsed, pose_fps=len(history)/elapsed if elapsed else 0,
                pipeline_active=config.use_pipeline)
    if court is not None:
        sequences = stable_sequences(history, fps, width, height, court=court,
                                     max_players=config.max_players, preview_ids=config.preview_ids,
                                     info=info, **(tracking_context or {}))
    else:
        sequences = stable_sequences(history, fps, width, height)
    if not sequences:
        empty = [PoseFrame(i, i/fps, [], width, height) for i in range(len(history))]
        sequences = {0: PoseSequence(empty, fps, width, height)}
    if progress_callback is not None:
        progress_callback(ProgressUpdate(100.0, "GPU/CPU 姿态估计与球路追踪", "姿态与球路处理完成",
                                         len(history), total_frames or len(history),
                                         len(history) / max(perf_counter() - started, 1e-9), 0.0))
    return sequences, ball.finish() if ball else None


def _estimator(name, gpu, config, info, options):
    if name not in _BACKENDS:
        raise ValueError(f"未注册的姿态后端：{name}")
    opts = dict(options)
    if name == "mediapipe":
        opts.setdefault("num_poses", 4)
    if gpu:
        if config.gpu_weights:
            opts["weights"] = config.gpu_weights
        if name == "yolo_pose_gpu":
            status = info["gpu_status"]
            if not (status["cuda"] and status["ultralytics"]):
                raise RuntimeError("请安装 CUDA 版 torch 和 ultralytics，检查 CUDA 驱动并提供本地姿态权重")
            opts["use_fp16"] = config.use_fp16
            opts.setdefault("imgsz", config.pose_imgsz)
            opts.setdefault("conf", config.pose_conf)
    return _BACKENDS[name](**opts)


class InferenceSession(ExitStack):
    """任务内持有推理权重。时序检测器在段首重置，跟踪器在 _stream 内重建。"""
    def __init__(self):
        super().__init__()
        self._poses = {}
        self._balls = {}
        self._status = None
        self.pose_fallback = None

    def status(self):
        if self._status is None:
            self._status = gpu_status()
        return self._status

    def estimator(self, name, config, info, options):
        if name not in self._poses:
            model = _estimator(name, True, config, info, options)
            self.callback(model.close)
            self._poses[name] = model
        else:
            reset = getattr(self._poses[name], "reset", None)
            if reset:
                reset()
        return self._poses[name]

    def ball_detector(self, settings, info, factory=None):
        key = (settings.ball_device, settings.ball_backend, settings.ball_weights, id(factory))
        if key not in self._balls:
            detector = create_detector(settings, info, factory)
            if hasattr(detector, "close"):
                self.callback(detector.close)
            metadata = {k: info[k] for k in ("ball_backend", "ball_device", "ball_fallback") if k in info}
            self._balls[key] = detector, metadata
        else:
            detector, metadata = self._balls[key]
            info.update(metadata)
            reset = getattr(detector, "reset", None)
            if reset:
                reset()
        return detector


def scheduled_analysis(path, config, backend, info, *, enable_reid=False, face_hook=None,
                       track_ball=False, table=None, ball_detector_factory=None,
                       court: CourtGeometry | None = None, frame_span=None, session=None,
                       tracking_context=None, progress_callback=None, crop_rect=None, **options):
    start = perf_counter()
    gpu = config.mode in ("gpu", "hybrid") and config.pose_device != "cpu"
    if gpu or (track_ball and config.mode in ("gpu", "hybrid") and config.ball_device != "cpu"
               and (config.ball_weights or config.ball_backend != "auto" or ball_detector_factory)):
        info["gpu_status"] = session.status() if session is not None else gpu_status()
    if gpu and session is not None and session.pose_fallback:
        info["pose_fallback"] = session.pose_fallback
        gpu = False
    fallback = False
    while True:
        name = config.gpu_backend if gpu else backend
        info.update(backend=name, pose_device="gpu" if gpu else "cpu", ball_device="off", ball_backend="off")
        try:
            with ExitStack() as stack:
                detector = None
                if track_ball:
                    with _backend_errors(_BallFailure):
                        if session is not None:
                            detector = session.ball_detector(config, info, ball_detector_factory)
                        else:
                            detector = create_detector(config, info, ball_detector_factory)
                            if hasattr(detector, "close"):
                                stack.callback(detector.close)
                        if info["ball_device"] == "gpu":
                            if config.ball_device == "cpu" or config.mode in ("cpu", "api"):
                                raise ValueError("所选 CPU 模式不支持 GPU 球检测器")
                        elif config.ball_device == "gpu":
                            raise RuntimeError("GPU 球检测需要指定有效 ball_weights 或 GPU 检测器")
                with _backend_errors(_PoseFailure):
                    if gpu and session is not None:
                        estimator = session.estimator(name, config, info, options)
                    else:
                        # MediaPipe VIDEO 内部带时序跟踪，每段须用独立实例。
                        estimator = _estimator(name, gpu, config, info, options)
                        stack.callback(estimator.close)
                result = _stream(path, estimator, detector, config, info, table, enable_reid,
                                 face_hook, court, frame_span, tracking_context,
                                 progress_callback, crop_rect)
                active = gpu or info["ball_device"] == "gpu"
                info.update(gpu_name=info.get("gpu_status", {}).get("gpu_name") if active else None,
                            fp16_active=bool((gpu and getattr(estimator, "fp16_active", False)) or
                                             (info["ball_device"] == "gpu" and getattr(detector, "fp16_active", False))),
                            analysis_seconds=perf_counter()-start)
                return result
        except _PoseFailure as exc:
            if not gpu:
                raise exc.__cause__ or exc
            if config.mode != "hybrid":
                raise RuntimeError(f"GPU 姿态后端 {name} 不可用：{exc}") from exc
            info["pose_fallback"] = f"{name} 不可用，回退 CPU：{exc}"
            if session is not None:
                session.pose_fallback = info["pose_fallback"]
            gpu = False
        except _BallFailure as exc:
            auto = config.ball_backend == "auto" and config.ball_device == "auto" and not ball_detector_factory
            if fallback or (config.mode != "hybrid" and not (auto and config.mode == "gpu")):
                raise
            info["ball_fallback"] = f"球检测器不可用，回退 CPU：{exc}"
            fallback = True
            config = replace(config, ball_backend="motion_cpu", ball_device="cpu")
            ball_detector_factory = None


def scheduled_poses(path, config, backend, info, **options):
    return scheduled_analysis(path, config, backend, info, **options)[0]


def extract_players(video_path, backend="mediapipe", *, enable_reid=False, face_hook=None,
                    **options):
    config = ComputeConfig(use_pipeline=False)
    return scheduled_poses(video_path, config, backend, {}, enable_reid=enable_reid,
                           face_hook=face_hook, **options)


def extract_pose_sequence(video_path, backend="mediapipe", **options) -> PoseSequence:
    return next(iter(extract_players(video_path, backend, **options).values()))


def _padded_crop(pose, width, height):
    points = [(p.x, p.y) for p in pose.landmarks
              if p.visibility >= .5 and 0 <= p.x <= 1 and 0 <= p.y <= 1]
    if len(points) < 2:
        return None
    xs, ys = zip(*points)
    x1, x2 = min(xs) * width, max(xs) * width
    y1, y2 = min(ys) * height, max(ys) * height
    if x1 == x2 or y1 == y2:
        return None
    pad_x = max(4, .25 * (x2 - x1))
    pad_y = max(4, .25 * (y2 - y1))
    return (max(0, floor(x1 - pad_x)), max(0, floor(y1 - pad_y)),
            min(width, ceil(x2 + pad_x)), min(height, ceil(y2 + pad_y)))


def _mapped_pose(original, refined, crop, width, height):
    if refined is None or len(refined.landmarks) != 33:
        return original
    x, y, right, bottom = crop
    w, h = right - x, bottom - y
    # 裁切区域可能包含两人，检查肩髋是否仍与锁定球员对齐。
    distances = []
    for side in ("left", "right"):
        for joint in ("shoulder", "hip"):
            name = f"{side}_{joint}"
            a, b = original.point(name), refined.point(name)
            if a and b:
                distances.append(np.hypot(b.x - (a.x * width - x) / w,
                                          b.y - (a.y * height - y) / h))
    if len(distances) < 2 or np.median(distances) > .22:
        return original

    points = []
    for i, point in enumerate(refined.landmarks):
        original_point = original.landmarks[i] if i < len(original.landmarks) else None
        if point.visibility >= .5 and isfinite(point.x) and isfinite(point.y):
            z = point.z * w / width if isfinite(point.z) else 0.0
            points.append(Landmark((x + point.x * w) / width, (y + point.y * h) / height,
                                   z, point.visibility))
        else:
            points.append(original_point or Landmark(0, 0, visibility=0))
    return replace(original, landmarks=points)


def refine_sequences(video_path, sequences: dict[int, PoseSequence], *, frame_span=None,
                     crop_rect=None) -> dict[int, PoseSequence]:
    """在锁定球员的带边距裁切上逐帧运行 MediaPipe，并映射回原图。"""
    frames = {key: list(sequence.frames) for key, sequence in sequences.items()}
    if not any(frame.landmarks for poses in frames.values() for frame in poses):
        return dict(sequences)
    with ExitStack() as stack:
        frames_in = (read_video(video_path) if frame_span is None and crop_rect is None else
                     read_video(video_path, crop_rect=crop_rect) if frame_span is None else
                     _clip_frames(video_path, frame_span, next(iter(sequences.values())).fps,
                                  crop_rect))
        source = stack.enter_context(closing(frames_in))
        estimator = None
        for index, seconds, image in source:
            height, width = image.shape[:2]
            for poses in frames.values():
                if index >= len(poses):
                    continue
                original = poses[index]
                crop = _padded_crop(original, width, height)
                if crop is None:
                    continue
                if estimator is None:
                    estimator = stack.enter_context(closing(MediaPipePoseBackend(image_mode=True)))
                x, y, right, bottom = crop
                refined = estimator.estimate(image[y:bottom, x:right], round(seconds * 1000))
                poses[index] = _mapped_pose(original, refined, crop, width, height)
    return {key: replace(sequence, frames=frames[key]) for key, sequence in sequences.items()}
