"""侧视乒乓球追踪与二维运动估计，所有点均用像素坐标。"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np

from .models import BallPoint, BallTrack
from .runtime import load_yolo, predict_yolo
from .video import read_video


@dataclass(frozen=True)
class TableConfig:
    net_x: float | None = None
    net_top_y: float | None = None
    table_y: float | None = None
    length_px: float | None = None

    def resolve(self, width, height, image=None):
        estimated = any(v is None for v in vars(self).values())
        line = _table_edge(image) if estimated and image is not None else None
        cx, y, span = line or (width/2, height*.60, width*.7)
        length = self.length_px if self.length_px is not None else span
        table = self.table_y if self.table_y is not None else y
        x = self.net_x if self.net_x is not None else cx
        top = self.net_top_y if self.net_top_y is not None else table - .1525 * length / 2.74
        if not (0 < length <= width and 0 < x < width and 0 <= top < table <= height):
            raise ValueError("请检查球台长度、网柱横坐标、网顶与台面像素位置")
        return dict(net_x=x, net_top_y=top, table_y=table, length_px=length,
                    estimated=estimated, source=("edge" if line else "proportion") if estimated else "manual")


def _table_edge(image):
    """在画面中下部寻找横跨中心的台边，排除贯穿整幅画面的背景线。"""
    h, w = image.shape[:2]
    edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 60, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, max(15, w//10),
                            minLineLength=.38*w, maxLineGap=.06*w)
    candidates = []
    if lines is not None:
        for x, y, u, v in lines.reshape(-1, 4).tolist():
            if (x < .4*w and u > .6*w and u-x < .96*w and abs(v-y) < .025*h
                    and .35*h < y < .83*h):
                candidates.append(((x+u)/2, (y+v)/2, u-x))
    return max(candidates, key=lambda line: line[2], default=None)


class BallDetector(Protocol):
    device: str

    def detect(self, image: np.ndarray) -> list[tuple[float, float]]:
        """返回本帧候选球心，按置信度降序排列。"""
        ...


class BatchBallDetector(BallDetector, Protocol):
    def detect_batch(self, images: list[np.ndarray]) -> list[list[tuple[float, float]]]: ...


class MotionDetector:
    device = "cpu"

    def __init__(self):
        self.previous = None

    def detect(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        previous, self.previous = self.previous, gray
        if previous is None:
            return []
        diff = cv2.absdiff(gray, previous)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        orange = cv2.inRange(hsv, (5, 105, 165), (33, 255, 255))
        white = cv2.inRange(hsv, (0, 0, 195), (179, 70, 255))
        h, w = gray.shape
        candidates = []
        contours = (c for mask in (orange, white)
                    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
        for contour in contours:
            x, y, a, b = cv2.boundingRect(contour)
            if min(a, b) < 3 or max(a, b) > max(12, min(h, w) * .048) or not .55 < a/b < 1.8:
                continue
            area = cv2.contourArea(contour)
            circularity = 4*math.pi*area / max(1, cv2.arcLength(contour, True)**2)
            if circularity < .55 or area < .32*a*b:
                continue
            motion = diff[y:y+b, x:x+a] > 16
            if motion.mean() < .12:
                continue
            score = circularity + .3*motion.mean() + .15*(orange[y:y+b, x:x+a].mean()/255)
            candidates.append((score, x+(a-1)/2, y+(b-1)/2))
        return [(x, y) for _, x, y in sorted(candidates, reverse=True)]


def _weights(weights, label):
    if not weights or not Path(weights).is_file():
        raise RuntimeError(f"{label} 需要通过 ball_weights 指定本地球检测权重：{weights}")
    return Path(weights)


class YoloBallDetector:
    device = "gpu"

    def __init__(self, weights=None, use_fp16=True):
        path = _weights(weights, "YOLO")
        if path.suffix.lower() != ".pt":
            raise RuntimeError("YOLO 球检测需要 .pt 权重")
        self.model = load_yolo(path, "detect")
        self.fp16_active = use_fp16
        names = self.model.names
        self.single = len(names) == 1
        self.classes = [i for i, name in names.items()
                        if self.single or name.lower() in ("sports ball", "ping pong ball", "table tennis ball")]
        if not self.classes:
            raise RuntimeError("请提供单类乒乓球或包含 sports ball 类别的 YOLO 检测权重")

    def detect(self, image):
        return self.detect_batch([image])[0]

    def detect_batch(self, images):
        if not images:
            return []
        results = predict_yolo(self.model, images, self.fp16_active, classes=self.classes)
        if hasattr(self.model, "predictor"):
            self.fp16_active = bool(self.model.predictor.model.fp16)
        return [self._centers(image, result) for image, result in zip(images, results, strict=True)]

    def _centers(self, image, result):
        if result.boxes is None:
            return []
        h, w = image.shape[:2]
        candidates = []
        for row in result.boxes.data.cpu().numpy():
            x, y, u, v, score, cls = map(float, row[:6])
            if cls not in self.classes or not (0 <= x < u <= w and 0 <= y < v <= h):
                continue
            if not self.single:
                if max(u-x, v-y) > max(12, min(w, h)*.06) or not .5 < (u-x)/(v-y) < 2:
                    continue
                crop = image[int(y):math.ceil(v), int(x):math.ceil(u)]
                if (crop.max(axis=2) >= 175).mean() < .15:
                    continue
            candidates.append((score, (x+u)/2, (y+v)/2))
        return [(x, y) for _, x, y in sorted(candidates, reverse=True)]

    def close(self):
        self.model = None


def _peak(heat, image):
    """只在主峰附近求加权质心，避免相距较远的多个亮点互相拉偏。"""
    heat = heat.astype(np.float32, copy=False)
    _, peak, _, (x, y) = cv2.minMaxLoc(heat)
    if not math.isfinite(peak) or peak < .5:
        return []
    left, top = max(0, x-4), max(0, y-4)
    patch = heat[top:y+5, left:x+5]
    moments = cv2.moments(np.where(patch >= peak*.5, patch, 0))
    cx = left + moments["m10"]/moments["m00"]
    cy = top + moments["m01"]/moments["m00"]
    h, w = image.shape[:2]
    return [(cx*w/heat.shape[1], cy*h/heat.shape[0])]


class TrackNetBallDetector:
    """输入 N×9×H×W，依次为 t-2、t-1、t 的 RGB。输出当前帧概率图。"""
    device = "gpu"

    def __init__(self, weights=None, use_fp16=True, size=(640, 360)):
        path = _weights(weights, "TrackNet")
        self.size = size
        self.tail = []
        self.session = None
        self.fixed_batch = None
        if path.suffix.lower() == ".onnx":
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise RuntimeError("TrackNet ONNX 需要 onnxruntime-gpu") from exc

            provider = "CUDAExecutionProvider"
            if provider not in ort.get_available_providers():
                raise RuntimeError("TrackNet ONNX 需要 onnxruntime-gpu 和 CUDAExecutionProvider")
            self.session = ort.InferenceSession(str(path), providers=[provider])
            if provider not in self.session.get_providers():
                raise RuntimeError("TrackNet ONNX 未能启用 CUDAExecutionProvider")
            self.session.disable_fallback()
            inp, = self.session.get_inputs()
            self.input_name = inp.name
            n, c, h, w = inp.shape
            if isinstance(c, int) and c != 9:
                raise RuntimeError("TrackNet ONNX 必须接受 9 通道输入")
            self.fixed_batch = n if isinstance(n, int) else None
            self.size = (w if isinstance(w, int) else size[0], h if isinstance(h, int) else size[1])
            self.fp16_active = inp.type == "tensor(float16)"
            if self.fp16_active and not use_fp16:
                raise RuntimeError("该 ONNX 模型要求 FP16 输入，请启用 FP16 或使用 FP32 模型")
        else:
            import torch

            self.fp16_active = use_fp16
            try:
                self.model = torch.jit.load(str(path), map_location="cuda:0").eval()
            except Exception as exc:
                raise RuntimeError("TrackNet 需要导出的 TorchScript .pt 或 ONNX，不能直接使用参数字典") from exc
            self.model = self.model.half() if use_fp16 else self.model.float()

    def _predict(self, frames):
        if self.session is not None:
            rgb = frames[:, :, :, ::-1].transpose(0, 3, 1, 2)
            windows = np.concatenate([rgb[:-2], rgb[1:-1], rgb[2:]], axis=1)
            batch = np.ascontiguousarray(windows, dtype=np.float32)
            batch /= 255
            if self.fp16_active:
                batch = batch.astype(np.float16)
            step = self.fixed_batch or len(batch)
            parts = []
            for start in range(0, len(batch), step):
                chunk = batch[start:start+step]
                n = len(chunk)
                if n < step:
                    chunk = np.pad(chunk, ((0, step-n), (0, 0), (0, 0), (0, 0)), mode="edge")
                parts.append(self.session.run(None, {self.input_name: chunk})[0][:n])
            return np.concatenate(parts)
        import torch

        with torch.inference_mode():
            # 批内共享相邻帧，窗口拼接和归一化在显卡上进行。
            rgb = torch.from_numpy(frames).to("cuda:0").flip(3).permute(0, 3, 1, 2)
            batch = torch.cat((rgb[:-2], rgb[1:-1], rgb[2:]), dim=1)
            batch = batch.half() if self.fp16_active else batch.float()
            output = self.model(batch.div_(255))
            if isinstance(output, (list, tuple)):
                output = output[0]
            return output.cpu().numpy()

    def detect(self, image):
        return self.detect_batch([image])[0]

    def detect_batch(self, images):
        if not images:
            return []
        missing = 2 - len(self.tail)
        frames = self.tail + [cv2.resize(im, self.size) for im in images]
        self.tail = frames[-2:]
        if len(frames) < 3:
            return [[] for _ in images]
        heat = self._predict(np.stack(frames))
        if heat.ndim == 4 and heat.shape[1] in (1, 3):
            heat = heat[:, -1]
        if heat.ndim != 3 or len(heat) != len(frames)-2:
            raise RuntimeError("TrackNet 输出应为 N×H×W 或 N×(1/3)×H×W 热力图")
        return [[] for _ in range(missing)] + [_peak(m, im) for m, im in zip(heat, images[missing:])]

    def close(self):
        self.tail.clear()
        self.session = self.model = None


_DETECTORS = {}


def register_ball_detector(name, factory):
    if not name.strip() or name == "auto" or not callable(factory):
        raise ValueError("请提供球检测器名称和工厂函数")
    _DETECTORS[name] = factory


def ball_backend_names():
    return tuple(_DETECTORS)


register_ball_detector("motion_cpu", MotionDetector)
register_ball_detector("yolo_ball_gpu", YoloBallDetector)
register_ball_detector("tracknet_gpu", TrackNetBallDetector)


def _auto_backend(weights):
    path = _weights(weights, "自动球检测")
    if path.suffix.lower() in (".onnx", ".torchscript") or "tracknet" in path.stem.lower():
        return "tracknet_gpu"
    # TorchScript 也可以使用任意 .pt 文件名。仅读取归档目录，不反序列化权重。
    try:
        with ZipFile(path) as archive:
            if any(name.endswith("/constants.pkl") for name in archive.namelist()):
                return "tracknet_gpu"
    except BadZipFile:
        pass
    return "yolo_ball_gpu"


def create_detector(config, info, factory=None):
    name = config.ball_backend
    if factory is not None:
        detector = factory()
        name = type(detector).__name__
    else:
        if name == "auto":
            if config.mode in ("cpu", "api") or config.ball_device == "cpu":
                name = "motion_cpu"
            elif not config.ball_weights:
                name = "motion_cpu"
                info["ball_fallback"] = "未指定 ball_weights，使用 CPU 帧差检测"
            else:
                name = _auto_backend(config.ball_weights)
        if name in ("yolo_ball_gpu", "tracknet_gpu"):
            _weights(config.ball_weights, name)
            if config.mode in ("cpu", "api") or config.ball_device == "cpu":
                raise RuntimeError("GPU 球检测需要 gpu 或 hybrid 模式及非 CPU 球设备")
            if not info["gpu_status"]["cuda"]:
                raise RuntimeError("球检测需要 CUDA")
            detector = _DETECTORS[name](weights=config.ball_weights, use_fp16=config.use_fp16)
        else:
            detector = _DETECTORS[name]()
    info.update(ball_backend=name, ball_device=getattr(detector, "device", "cpu"))
    return detector


class BallFilter:
    """状态为 x、y、vx、vy。用已知重力作控制量，短时失配只外推三帧。"""

    def __init__(self, width, gravity):
        self.width = width
        self.gravity = gravity
        self.filter = cv2.KalmanFilter(4, 2)
        self.filter.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        self.filter.measurementMatrix = np.eye(2, 4, dtype=np.float32)
        self.filter.processNoiseCov = np.diag([2, 2, 8, 8]).astype(np.float32)
        self.filter.measurementNoiseCov = np.eye(2, dtype=np.float32)
        self.last = None
        self.gap = 0

    def update(self, i, candidates):
        k = self.filter
        if self.last is None:
            if not candidates:
                return None
            x, y = candidates[0]
            k.statePost = np.array([[x], [y], [0], [0]], np.float32)
            k.errorCovPost = np.diag([1, 1, 1000, 1000]).astype(np.float32)
        else:
            state = k.predict()
            state[1, 0] += self.gravity / 2
            state[3, 0] += self.gravity
            k.statePre = state
            prediction = state[:2, 0]
            best = min(candidates, key=lambda xy: np.linalg.norm(prediction - xy), default=None)
            gate = max(.12*self.width, 2.6*np.linalg.norm(state[2:]))
            if best is None or np.linalg.norm(prediction - best) > gate:
                self.gap += 1
                if self.gap > 3:
                    self.last = None
                    return None
                k.statePost = state
                return BallPoint(i, *map(float, prediction), predicted=True)
            corrected = k.correct(np.array(best, np.float32).reshape(2, 1))
            # 折返或弹台时快速重置速度，避免把真实折点抹平。
            delta = (np.asarray(best) - self.last) / (self.gap + 1)
            if np.linalg.norm(delta - state[2:, 0]) > max(5, .015*self.width):
                corrected[:, 0] = [*best, *delta]
                k.statePost = corrected
            x, y = corrected[:2, 0]
        self.gap = 0
        self.last = np.array([x, y])
        return BallPoint(i, float(x), float(y))


class BallTracker:
    def __init__(self, fps, table=None):
        self.fps = fps
        self.table = table or TableConfig()
        self.points = []

    def update(self, index, image, candidates):
        if index == 0:
            self.height, width = image.shape[:2]
            self.calibration = self.table.resolve(width, self.height, image)
            self.filter = BallFilter(width, 9.81 * self.calibration["length_px"] / 2.74 / self.fps**2)
        point = self.filter.update(index, candidates)
        if point:
            self.points.append(point)

    def finish(self):
        return _confirmed_track(self.points, self.fps, self.height, self.calibration)


def track_ball(path, sequence, table=None, detector=None):
    tracker = BallTracker(sequence.fps, table)
    detector = detector or MotionDetector()
    for i, _, image in read_video(path):
        tracker.update(i, image, detector.detect(image))
    return tracker.finish()


def _confirmed_track(points, fps, h, calibration):
    # 去除单帧闪烁及其外推，孤立噪点不进入球路统计。
    seen = {p.frame_index for p in points if not p.predicted}
    confirmed = {i for i in seen if i-1 in seen or i+1 in seen}
    points = [p for p in points if p.frame_index in confirmed or
              (p.predicted and any(p.frame_index-j in confirmed for j in range(1, 4)))]
    return analyze_track(points, fps, h, calibration)


def analyze_track(points, fps, height, calibration):
    track = BallTrack(points=points, calibration=calibration)
    net, top = calibration["net_x"], calibration["net_top_y"]
    scale = 2.74 / calibration["length_px"]
    speeds = []
    for a, b in zip(points, points[1:]):
        if b.frame_index != a.frame_index + 1 or a.predicted or b.predicted:
            continue
        b.speed_px_s = math.hypot(b.x-a.x, b.y-a.y) * fps
        speeds.append(b.speed_px_s)
        if min(a.x, b.x) <= net < max(a.x, b.x):
            t = (net - a.x) / (b.x - a.x)
            clearance = top - (a.y + (b.y-a.y)*t)
            track.crossings.append(dict(frame=a.frame_index + int(t >= .5),
                                        height_normalized=clearance/height, height_cm=clearance*scale*100))
    if speeds:
        track.speed_px_s = float(np.mean(speeds))
        track.speed_m_s = track.speed_px_s * scale
    for a, b, c in zip(points, points[1:], points[2:]):
        if any(p.predicted for p in (a, b, c)) or c.frame_index - a.frame_index != 2:
            continue
        dx, dy = b.x-a.x, b.y-a.y
        u, v = c.x-b.x, c.y-b.y
        if min(math.hypot(dx, dy), math.hypot(u, v)) < 1:
            continue
        if dy > 1 and v < -1 and abs(b.y-calibration["table_y"]) < height*.055 and dx*u >= 0:
            track.bounces.append(b.frame_index)
        elif dx*u < 0 and dx*u + dy*v < 0:
            track.turns.append(b.frame_index)
    track.spin, track.spin_reason = estimate_spin(track, fps)
    return track


def estimate_spin(track, fps, swings=()):
    """按飞行段分开拟合，排除预测帧和断点。只估计整段趋势。"""
    splits = set(track.bounces + track.turns)
    segments, segment = [], []
    for p in track.points:
        if p.predicted or (segment and p.frame_index != segment[-1].frame_index + 1):
            segments.append(segment)
            segment = []
        if not p.predicted:
            segment.append(p)
        if p.frame_index in splits:
            segments.append(segment)
            segment = [p]
    segments.append(segment)
    scale = 2.74 / track.calibration["length_px"]
    accelerations = []
    for flight in segments:
        if len(flight) < 6:
            continue
        t = np.arange(len(flight)) / fps
        xy = np.array([(p.x, p.y) for p in flight])
        fit = np.polyfit(t, xy, 2)
        residual = xy - np.column_stack([t*t, t, np.ones(len(t))]) @ fit
        if np.sqrt(np.mean(residual**2)) < max(2, .008/scale):
            accelerations.append(fit[0] * 2 * scale)
    if not accelerations:
        return "unknown", "缺少至少 6 帧连续、可拟合的飞行观测"
    ax, ay = np.median(accelerations, axis=0)
    score = (ay-9.81)/9.81
    evidence = [f"飞行段 {len(accelerations)} 段，估算下落加速度 {ay:.1f} m/s²，横向 {ax:.1f} m/s²"]
    by_frame = {p.frame_index: p for p in track.points}
    changes = []
    for i in track.bounces:
        a, b, c = [by_frame[j] for j in (i-1, i, i+1)]
        before, after = (abs(b.x-a.x), abs(b.y-a.y)), (abs(c.x-b.x), abs(c.y-b.y))
        ratio = math.hypot(*after) / max(1, math.hypot(*before))
        angle = math.degrees(math.atan2(*after[::-1]) - math.atan2(*before[::-1]))
        changes.append((ratio, angle))
    if changes:
        ratio, angle = np.median(changes, axis=0)
        score += np.clip((ratio-1)*.35 - angle/180, -.2, .2)
        evidence.append(f"弹台速度比 {ratio:.2f}，出入角差 {angle:.1f}°")
    if swings:
        lift = float(np.median(swings))
        score += .12*np.clip(lift/.04, -1, 1)
        evidence.append(f"触拍前后腕部上移 {lift:.3f} 个画面高度")
    if abs(ax) > 4 and abs(ax) > abs(ay-9.81):
        spin = "sidespin"
    elif score > .25:
        spin = "topspin"
    elif score < -.25:
        spin = "backspin"
    else:
        spin = "no_spin"
    return spin, "；".join(evidence) + "。仅为二维趋势估计。"
