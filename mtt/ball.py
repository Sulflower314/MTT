"""乒乓球追踪与二维运动估计，所有点均用像素坐标。"""

import math
from time import perf_counter
from collections import deque
from contextlib import closing
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from typing import Protocol
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np

from .models import BallDiagnostics, BallPoint, BallTrack, ComputeConfig, ProgressUpdate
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
        return dict(net_x=float(x), net_top_y=float(top), table_y=float(table), length_px=float(length),
                    estimated=bool(estimated), source=("edge" if line else "proportion") if estimated else "manual")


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


DEFAULT_BALL_MODEL = Path(__file__).resolve().parents[1] / "models" / "tt_ball_yolo.pt"
_STATIC_RADIUS = 2.5
_MAX_MISSING = 4


class _MotionHistory:
    """用画面多处角点估计镜头平移，再对齐最近两帧。"""

    def __init__(self):
        self.frames = deque(maxlen=2)
        self.small = None
        self.scale = 1.0
        self.offset = (0., 0.)
        self.mask = None
        self.brighter = None
        self.lookahead = None

    @staticmethod
    def _small(gray):
        h, w = gray.shape
        scale = min(1., 320 / max(h, w))
        return cv2.resize(gray, (max(1, round(w*scale)), max(1, round(h*scale))),
                          interpolation=cv2.INTER_AREA)

    @staticmethod
    def _aligned(gray, dx, dy):
        if abs(dx) + abs(dy) < .25:
            return gray
        h, w = gray.shape
        return cv2.warpAffine(gray, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h),
                              borderMode=cv2.BORDER_REPLICATE)

    def update(self, image, following=None):
        if self.lookahead is not None and self.lookahead[0] is image:
            _, gray, small, (dx, dy) = self.lookahead
        else:
            height, width = image.shape[:2]
            self.scale = min(1.0, 640.0 / max(height, width))
            if self.scale < 1.0:
                resized = cv2.resize(image, (max(1, round(width * self.scale)),
                                             max(1, round(height * self.scale))),
                                     interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            else:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            small = self._small(gray)
            if self.frames and self.frames[-1][0].shape != gray.shape:
                self.__init__()
                self.scale = min(1.0, 640.0 / max(height, width))
            dx, dy = self._translation(self.small, small)
        self.lookahead = None
        self.small = small
        sx, sy = gray.shape[1] / small.shape[1], gray.shape[0] / small.shape[0]
        ox, oy = self.offset
        self.offset = ox + dx * sx, oy + dy * sy
        self.mask = self.brighter = previous_brighter = None
        # 离线使用以当前帧为中心的相邻差分，流式接口无后帧时保留因果差分。
        history = [self.frames[-1]] if following is not None and self.frames else self.frames
        for previous, (px, py) in history:
            previous = self._aligned(previous, self.offset[0]-px, self.offset[1]-py)
            changed = cv2.absdiff(gray, previous) > 16
            self.mask = changed if self.mask is None else self.mask & changed
            if following is not None:
                previous_brighter = cv2.subtract(gray, previous) > 16
        if following is not None:
            if following.shape[:2] == (round(gray.shape[0] / self.scale),
                                      round(gray.shape[1] / self.scale)) and self.scale < 1.0:
                resized = cv2.resize(following, (gray.shape[1], gray.shape[0]),
                                     interpolation=cv2.INTER_AREA)
                future = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            else:
                future = cv2.cvtColor(following, cv2.COLOR_BGR2GRAY)
            if future.shape == gray.shape:
                future_small = self._small(future)
                shift = self._translation(small, future_small)
                self.lookahead = following, future, future_small, shift
                future = self._aligned(future, -shift[0] * sx, -shift[1] * sy)
                if previous_brighter is None:
                    self.mask = cv2.absdiff(gray, future) > 16
                else:
                    self.mask &= cv2.absdiff(gray, future) > 16
                    self.brighter = previous_brighter, cv2.subtract(gray, future) > 16
        self.frames.append((gray, self.offset))
        if self.scale < 1.0 and self.mask is not None:
            height, width = image.shape[:2]
            return cv2.resize(np.uint8(self.mask), (width, height),
                              interpolation=cv2.INTER_NEAREST).astype(bool)
        return self.mask

    @staticmethod
    def _translation(previous, current):
        if previous is None or min(current.shape) < 16:
            return 0., 0.
        h, w = current.shape
        cells = []
        for row in range(3):
            for col in range(4):
                x, y = col*w//4, row*h//3
                region = previous[y:(row+1)*h//3, x:(col+1)*w//4]
                corners = cv2.goodFeaturesToTrack(region, 8, .04, 7)
                if corners is not None:
                    cells.append(corners + np.float32([x, y]))
        if not cells:
            return 0., 0.
        corners = np.concatenate(cells)
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, corners, None,
                                                      winSize=(15, 15), maxLevel=1)
        if tracked is None:
            return 0., 0.
        valid = status.ravel() == 1
        locations = corners.reshape(-1, 2)[valid]
        shifts = tracked.reshape(-1, 2)[valid] - locations
        if len(shifts) < 8:
            return 0., 0.
        median = np.median(shifts, axis=0)
        agreeing = np.linalg.norm(shifts - median, axis=1) < .8
        if agreeing.sum() < max(8, .6*len(shifts)):
            return 0., 0.
        cells = (locations[agreeing] * (4/w, 3/h)).astype(int)
        if len(set(map(tuple, cells))) < 4:
            return 0., 0.
        dx, dy = np.median(shifts[agreeing], axis=0)
        return (float(dx), float(dy)) if math.hypot(dx, dy) >= .35 else (0., 0.)


def _bright_streaks(image, brighter):
    """收集比相邻两帧亮的白色球心和横向曝光拖影。"""
    if brighter is None:
        return []
    height, width = image.shape[:2]
    scale = min(1.0, 640.0 / max(height, width))
    if scale < 1.0:
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
        brighter = tuple(cv2.resize(np.uint8(mask), (image.shape[1], image.shape[0]),
                                    interpolation=cv2.INTER_NEAREST).astype(bool)
                         for mask in brighter)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blue, green, red = cv2.split(image)
    color_range = cv2.subtract(cv2.max(cv2.max(blue, green), red),
                               cv2.min(cv2.min(blue, green), red))
    white = (gray >= 165) & (color_range <= 75)
    previous, following = brighter
    overlap = previous & following
    # 压缩会在细拖影中留下小孔，闭运算连接同一条亮斑。
    mask = cv2.morphologyEx(np.uint8(white), cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    h, w = gray.shape
    candidates = []
    for contour in contours:
        x, y, a, b = cv2.boundingRect(contour)
        if not (3 <= b <= max(20, .045*h) and 3 <= a <= max(100, .18*w) and .55 <= a/b <= 8):
            continue
        area = cv2.contourArea(contour)
        if area < .28*a*b:
            continue
        box = np.s_[y:y+b, x:x+a]
        shared = np.mean(white[box] & overlap[box])
        if shared < .08:
            # 相邻拖影重叠时，分别检查拖影两端在前后帧中的亮度变化。
            if a/b < 1.8 or min(np.mean(white[box] & previous[box]),
                                np.mean(white[box] & following[box])) < .1:
                continue
        moments = cv2.moments(contour)
        score = area/(a*b) + gray[box].mean()/255 + shared
        candidates.append((score, (moments["m10"]/area/scale, moments["m01"]/area/scale)))
    # 曝光拖影会混入背景颜色，在亮度增量上找细长、近水平的运动轮廓。
    movement = cv2.morphologyEx(np.uint8(overlap), cv2.MORPH_OPEN, np.ones((3, 5), np.uint8))
    movement = cv2.morphologyEx(movement, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
    for contour in cv2.findContours(movement, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, a, b = cv2.boundingRect(contour)
        if not (.012*w <= a <= .11*w and 3 <= b <= .04*h and 1.6*b <= a <= 14*b):
            continue
        area = cv2.contourArea(contour)
        if area < .28*a*b or gray[y:y+b, x:x+a].mean() < 70:
            continue
        candidates.append((3 + area/(a*b), ((x+.5*a)/scale, (y+.5*b)/scale)))
    return [xy for _, xy in sorted(candidates, reverse=True)[:12]]


class MotionDetector:
    device = "cpu"

    def __init__(self):
        self.reset()

    def reset(self):
        self._motion = _MotionHistory()
        self._static_rejected = 0

    def detect(self, image, following=None):
        motion_mask = self._motion.update(image, following)
        self._static_rejected = 0
        if motion_mask is None:
            return []
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        orange = cv2.inRange(hsv, (5, 105, 165), (33, 255, 255))
        white = cv2.inRange(hsv, (0, 0, 195), (179, 70, 255))
        h, w = motion_mask.shape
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
            motion = motion_mask[y:y+b, x:x+a].mean()
            if motion < .12:
                self._static_rejected += 1
                continue
            score = circularity + .3*motion + .15*(orange[y:y+b, x:x+a].mean()/255)
            candidates.append((score, x+(a-1)/2, y+(b-1)/2))
        return [(x, y) for _, x, y in sorted(candidates, reverse=True)]


def _weights(weights, label):
    if not weights or not Path(weights).is_file():
        raise RuntimeError(f"{label} 需要通过 ball_weights 指定本地球检测权重：{weights}")
    return Path(weights)


class YoloBallDetector:
    device = "gpu"

    def __init__(self, weights=None, use_fp16=True, *, imgsz=None, conf=None):
        path = _weights(weights, "YOLO")
        if path.suffix.lower() != ".pt":
            raise RuntimeError("YOLO 球检测需要 .pt 权重")
        self.model = load_yolo(path, "detect")
        self.fp16_active = use_fp16
        self.options = {key: value for key, value in (("imgsz", imgsz), ("conf", conf))
                        if value is not None}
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
        results = predict_yolo(self.model, images, self.fp16_active, classes=self.classes,
                               **self.options)
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None:
            self.fp16_active = bool(predictor.model.fp16)
        return [self._centers(image, result) for image, result in zip(images, results, strict=True)]

    def detect_roi(self, image, center):
        h, w = image.shape[:2]
        a, b = min(w, 384), min(h, 384)
        x = min(max(round(center[0]) - a//2, 0), w-a)
        y = min(max(round(center[1]) - b//2, 0), h-b)
        crop = cv2.resize(image[y:y+b, x:x+a], (a*2, b*2), interpolation=cv2.INTER_LINEAR)
        return [(x+u/2, y+v/2) for u, v in self.detect(crop)]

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

    def reset(self):
        self.tail.clear()

    def close(self):
        self.reset()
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
    weights = config.ball_weights
    if factory is not None:
        detector = factory()
        name = type(detector).__name__
    else:
        if name == "auto":
            if config.mode in ("cpu", "api") or config.ball_device == "cpu":
                name = "motion_cpu"
            elif not weights and not DEFAULT_BALL_MODEL.is_file():
                name = "motion_cpu"
                info["ball_fallback"] = "未找到本地 tt_ball_yolo.pt 或指定的 ball_weights，使用 CPU 帧差检测"
            else:
                weights = weights or DEFAULT_BALL_MODEL
                name = _auto_backend(weights)
        if name in ("yolo_ball_gpu", "tracknet_gpu"):
            _weights(weights, name)
            if config.mode in ("cpu", "api") or config.ball_device == "cpu":
                raise RuntimeError("GPU 球检测需要 gpu 或 hybrid 模式及非 CPU 球设备")
            if not info.get("gpu_status", {}).get("cuda"):
                raise RuntimeError("球检测需要 CUDA")
            options = dict(imgsz=config.ball_imgsz, conf=config.ball_conf) if name == "yolo_ball_gpu" else {}
            detector = _DETECTORS[name](weights=weights, use_fp16=config.use_fp16, **options)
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
        self.diagnostics = BallDiagnostics()

    def update(self, index, image, candidates):
        if index == 0:
            self.height, width = image.shape[:2]
            self.calibration = self.table.resolve(width, self.height, image)
            self.filter = BallFilter(width, 9.81 * self.calibration["length_px"] / 2.74 / self.fps**2)
        point = self.filter.update(index, candidates)
        if point:
            self.points.append(point)
        self.diagnostics.total_frames += 1

    def finish(self):
        track = _confirmed_track(self.points, self.fps, self.height, self.calibration)
        self.diagnostics.detected_frames = sum(not p.predicted for p in track.points)
        track.diagnostics = self.diagnostics
        return track


def _court_calibration(table, court, width, height, image):
    if court is None or (court.confidence < .5 and court.source != "manual"):
        return (table or TableConfig()).resolve(width, height, image)
    table = table or TableConfig()
    length = None
    polygon = getattr(court, "table_polygon", ()) if court is not None else ()
    net_polygon = getattr(court, "net_polygon", ()) if court is not None else ()
    if polygon and len(polygon) == 4:
        points = np.asarray(polygon, dtype=np.float32)
        edge_lengths = [np.linalg.norm(points[(i + 1) % 4] - points[i]) for i in range(4)]
        length = max(edge_lengths[0], edge_lengths[2], edge_lengths[1], edge_lengths[3])
    if court.table_bbox and court.orientation == "side":
        x1, _, x2, _ = court.table_bbox
        if 0 < x1 < x2 < width-1:
            length = x2-x1
    top = court.net_top_y
    surface = table.table_y if table.table_y is not None else court.table_y
    net_x = court.net_x
    if net_polygon and len(net_polygon) == 4:
        net_points = np.asarray(net_polygon, dtype=np.float32)
        top = float(np.mean(net_points[:2, 1]))
        surface = float(np.mean(net_points[2:, 1]))
        net_x = float(np.mean(net_points[:2, 0]))
        if length is None:
            length = float(np.linalg.norm(net_points[1] - net_points[0]))
    if top is not None and (top < 0 or (surface is not None and top >= surface)):
        top = None
    geometry = TableConfig(net_x if net_x and 0 < net_x < width else None,
                           top, surface if surface and 0 < surface <= height else None, length)
    fields = {name: value if value is not None else getattr(geometry, name)
              for name, value in vars(table).items()}
    if fields["net_top_y"] is not None and table.net_top_y is None and fields["table_y"] is None:
        fields["net_top_y"] = None
    result = TableConfig(**fields).resolve(width, height, image)
    if any(value is None for value in vars(table).values()):
        result.update(estimated=bool(court.source != "manual" or result["estimated"]), source=court.source)
    result.update(net_x=float(result["net_x"]), net_top_y=float(result["net_top_y"]),
                  table_y=float(result["table_y"]), length_px=float(result["length_px"]),
                  estimated=bool(result["estimated"]))
    return result


def _net_line(court, calibration):
    polygon = getattr(court, "net_polygon", ()) if court is not None else ()
    if court is not None and court.orientation == "end" and polygon and len(polygon) == 4:
        (x, y), (u, v) = polygon[:2]
        if abs(u - x) > 1 or abs(v - y) > 1:
            dx, dy = u - x, v - y
            return lambda a, b: ((a - x) * dy - (b - y) * dx) / max(1., math.hypot(dx, dy))
    if court is not None and court.orientation == "end" and len(court.net_posts) == 2:
        (x, y), (u, v) = court.net_posts
        if abs(u-x) > 1:
            slope = (v-y)/(u-x)
            return lambda a, b: b-y-slope*(a-x)
    net = calibration["net_x"]
    return lambda x, y: x-net


def _segment_distance(xy, a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]
    length = dx*dx + dy*dy
    if not length:
        return math.dist(xy, a)
    t = ((xy[0]-a[0])*dx + (xy[1]-a[1])*dy) / length
    t = max(0., min(1., t))
    return math.hypot(xy[0]-a[0]-t*dx, xy[1]-a[1]-t*dy)


class _PlayerRegions:
    """预计算挥拍时间段，并按当前姿态检查躯干、腿和持拍侧。"""

    def __init__(self, players, court, size, net_line, fps):
        self.w, self.h = size
        self.scale = min(size)
        self.frames = []
        self.windows = []
        self.corridor = None
        self.net_line = net_line
        centers = []
        for sequence in players.values():
            poses = {frame.frame_index: frame for frame in sequence.frames if frame.landmarks}
            self.frames.append(poses)
            self.windows.append(self._action_windows(poses, fps))
            points = [self._pixel(pose, "left_hip") or self._pixel(pose, "left_shoulder")
                      for pose in poses.values()]
            points = [point for point in points if point is not None]
            if points:
                centers.append(np.median(points, axis=0))
        self.flight_margin = max(4, round(.8*fps))
        reliable = court is not None and (court.source == "manual" or court.confidence >= .5)
        if reliable and len(centers) == 2:
            sides = [net_line(*center) for center in centers]
            if min(sides) < 0 < max(sides):
                reach = .13*self.scale
                self.corridor = min(sides)-reach, max(sides)+reach
        self.has_action = self.corridor is not None and all(self.windows)

    def _pixel(self, pose, name):
        p = pose.point(name)
        return (p.x*self.w, p.y*self.h) if p else None

    def _action_windows(self, poses, fps):
        windows = []
        for side in ("left", "right"):
            previous = None
            spans = []
            for index, pose in sorted(poses.items()):
                wrist, shoulder = (pose.point(f"{side}_{part}") for part in ("wrist", "shoulder"))
                if wrist is None or shoulder is None:
                    previous = None
                    continue
                relative = wrist.x-shoulder.x, wrist.y-shoulder.y
                if previous is not None:
                    last, position = previous
                    if 0 < index-last <= 2 and math.dist(position, relative)*fps/(index-last) >= .45:
                        lo, hi = index-max(2, round(.12*fps)), index+max(2, round(.18*fps))
                        if spans and lo <= spans[-1][1]:
                            spans[-1] = spans[-1][0], hi, side
                        else:
                            spans.append((lo, hi, side))
                previous = index, relative
            windows.extend(spans)
        return windows

    def frame(self, index):
        regions = []
        in_action = False
        for frames, windows in zip(self.frames, self.windows):
            active = {side for lo, hi, side in windows if lo-2 <= index <= hi+2}
            in_action |= any(lo-self.flight_margin <= index <= hi+self.flight_margin
                             for lo, hi, _ in windows)
            pose = frames.get(index)
            if pose is None:
                continue
            torso = [self._pixel(pose, name) for name in
                     ("left_shoulder", "right_shoulder", "right_hip", "left_hip")]
            torso = [point for point in torso if point is not None]
            hull = cv2.convexHull(np.float32(torso)) if len(torso) >= 3 else None
            legs, wrists = [], []
            for side in ("left", "right"):
                joints = [self._pixel(pose, f"{side}_{part}") for part in ("hip", "knee", "ankle")]
                legs.extend((a, b) for a, b in zip(joints, joints[1:]) if a is not None and b is not None)
                wrist = self._pixel(pose, f"{side}_wrist")
                elbow = self._pixel(pose, f"{side}_elbow")
                if wrist is not None:
                    wrists.append((wrist, elbow if side in active else None))
            regions.append((hull, legs, wrists))
        return regions, in_action

    def reject(self, xy, frame_regions):
        regions, in_action = frame_regions
        protected = False
        for hull, legs, wrists in regions:
            near_wrist = False
            for wrist, elbow in wrists:
                reach = math.dist(xy, wrist)
                if reach <= max(7, .052*self.scale):
                    near_wrist = True
                elif elbow is not None and reach <= .13*self.scale:
                    dx, dy = wrist[0]-elbow[0], wrist[1]-elbow[1]
                    dot = (xy[0]-wrist[0])*dx + (xy[1]-wrist[1])*dy
                    near_wrist |= dot > .35*reach*math.hypot(dx, dy)
            protected |= near_wrist
            in_torso = hull is not None and cv2.pointPolygonTest(hull, xy, True) >= -.012*self.scale
            in_legs = any(_segment_distance(xy, a, b) <= .025*self.scale for a, b in legs)
            if (in_torso or in_legs) and not near_wrist:
                return "body_rejected", protected
        if self.corridor is not None and not protected:
            lo, hi = self.corridor
            if not lo <= self.net_line(*xy) <= hi or (self.has_action and not in_action):
                return "action_rejected", protected
        return None, protected


def _envelope(court, width, height, player_count):
    if court is None or court.ball_envelope is None:
        return 0, 0, width, height
    x1, y1, x2, y2 = court.ball_envelope
    if court.source != "manual" and court.confidence < .5:
        x1, y1, x2, y2 = x1-.12*width, y1-.16*height, x2+.12*width, y2+.16*height
    if player_count < 2 and court.table_bbox is not None:
        left, _, right, _ = court.table_bbox
        if left <= .04*width:
            x1 = 0
        if right >= .96*width:
            x2 = width
    return max(0, x1), max(0, y1), min(width, x2), min(height, y2)


class _CandidateFilter:
    def __init__(self, bounds, regions, diagnostics):
        self.bounds = bounds
        self.regions = regions
        self.diagnostics = diagnostics
        self.recent = deque(maxlen=3)

    def frame(self, index, image, motion):
        self.h, self.w = image.shape[:2]
        self.motion = motion
        self.frame_regions = self.regions.frame(index)
        self.seen = []
        self.accepted = []

    def add(self, points, *, rank=0, roi=False, moving=False, near=None):
        ox, oy = self.motion.offset
        x1, y1, x2, y2 = self.bounds
        for j, (x, y) in enumerate(points):
            xy = float(x), float(y)
            if not (x1 <= x < min(self.w, x2) and y1 <= y < min(self.h, y2)):
                self.diagnostics.envelope_rejected += 1
                continue
            if near is not None and not near(xy):
                continue
            if any(math.dist(xy, candidate[0]) < _STATIC_RADIUS for candidate in self.accepted):
                continue
            stable = x-ox, y-oy
            recurrent = any(math.dist(stable, point) < _STATIC_RADIUS
                            for previous in self.recent for point in previous)
            self.seen.append(stable)
            if (recurrent or not self.recent or self.motion.brighter is not None) and not moving and self.motion.mask is not None:
                u, v = round(x), round(y)
                patch = self.motion.mask[max(0, v-3):v+4, max(0, u-3):u+4]
                if not patch.size or patch.mean() < .18:
                    self.diagnostics.static_rejected += 1
                    continue
            rejected, protected = self.regions.reject(xy, self.frame_regions)
            if rejected:
                setattr(self.diagnostics, rejected, getattr(self.diagnostics, rejected)+1)
                continue
            self.accepted.append((xy, min(12, rank+j), protected, roi))

    def finish(self):
        self.recent.append(self.seen)
        return self.accepted


@dataclass
class _FlightPoint:
    point: BallPoint
    previous: "_FlightPoint | None"
    score: float
    count: int
    heading: int
    velocity: tuple[float, float] | None
    acceleration: float
    traveled: float
    protected: bool
    roi: bool
    start: int
    turned: bool = False


class _FlightSearch:
    """每帧保留多个球路，按长度、折返和飞行弧线给关联评分。"""

    def __init__(self, width, height, fps, calibration, net_line, table_polygon=None):
        self.scale = min(width, height)
        self.table_y = calibration["table_y"]
        self.gravity = 9.81*calibration["length_px"]/2.74/fps**2
        self.speed = max(16., min(.26*self.scale, .36*calibration["length_px"])*30/fps)
        self.span = calibration["length_px"]
        self.net_line = net_line
        self.table_polygon = None
        if table_polygon and len(table_polygon) == 4:
            candidate = np.asarray(table_polygon, dtype=np.float32)
            # 自动矩形 ROI 只有窄台边信息，沿用旧的台面 y 判断。
            slopes = [abs(candidate[(i + 1) % 4, 1] - candidate[i, 1])
                      for i in (0, 2)]
            if max(slopes) > .02 * max(width, height):
                self.table_polygon = candidate
        self.active = []
        self.best = None
        self.rallies = []

    def _predict(self, node, index):
        dt = index-node.point.frame_index
        vx, vy = node.velocity
        return node.point.x+vx*dt, node.point.y+vy*dt+node.acceleration*dt*(dt+1)/2

    def predictions(self, index, width, height):
        for node in self.active:
            if node.velocity is not None and 0 < index-node.point.frame_index <= _MAX_MISSING+1:
                x, y = self._predict(node, index)
                # 从当前最优分支最近的实测球心重建短时卡尔曼状态，避免串入其他假设。
                recent = []
                while node is not None and len(recent) < 5:
                    recent.append(node.point)
                    node = node.previous
                recent.reverse()
                kalman = BallFilter(width, self.gravity)
                for p in recent:
                    kalman.update(p.frame_index, [(p.x, p.y)])
                if all(b.frame_index == a.frame_index + 1 for a, b in zip(recent, recent[1:])):
                    for i in range(recent[-1].frame_index + 1, index + 1):
                        result = kalman.update(i, [])
                    if result and math.dist((result.x, result.y), (x, y)) < .08*self.scale:
                        x, y = result.x, result.y
                if 0 <= x < width and 0 <= y < height:
                    yield x, y

    def _extend(self, node, point, rank, protected, roi):
        a = node.point
        dt = point.frame_index-a.frame_index
        vx, vy = (point.x-a.x)/dt, (point.y-a.y)/dt
        speed = math.hypot(vx, vy)
        if speed > self.speed:
            return None
        score = node.score + 2.4 - .075*rank - .32*(dt-1)
        acceleration = self.gravity
        turned = node.turned
        if speed < max(_STATIC_RADIUS, .012*self.span):
            score -= 2.2
        if node.velocity is not None:
            ux, uy = node.velocity
            side, next_side = self.net_line(a.x, a.y), self.net_line(point.x, point.y)
            reversal = ux*vx < 0 and ux*vx + uy*vy < 0
            if (reversal and (node.protected or abs(side) > .39*self.span)
                    and min(abs(ux), abs(vx)) > _STATIC_RADIUS):
                # 同半台连续反向常来自球衣商标和手腕交替亮起。
                if turned or abs(vx) < .02*self.span or (dt > 1 and abs(vx) > 2.5*abs(ux)):
                    return None
                turned = True
                if abs(vy) > max(.05*self.scale, abs(vx)*.75):
                    return None
                score -= .45 if node.protected else 1.25
            elif (uy > 1 and vy < -1 and abs(a.y-self.table_y) < .055*self.scale
                  and ux*vx > 0 and abs(ux-vx) < max(12., .7*abs(ux))):
                score -= .25
            else:
                predicted = self._predict(node, point.frame_index)
                error = math.dist(predicted, (point.x, point.y))/dt
                gate = max(8., .027*self.scale, .7*math.hypot(ux, uy))
                if error > 1.6*gate:
                    return None
                score -= 2.65*error/gate
                if abs(vx-ux) <= .3*gate and abs((vy-uy)/dt) <= .45*gate:
                    acceleration = .3*node.acceleration + .7*(vy-uy)/dt
        else:
            side, next_side = self.net_line(a.x, a.y), self.net_line(point.x, point.y)
        heading = node.heading
        if (side <= 0 < next_side or next_side <= 0 < side) and abs(side-next_side) >= _STATIC_RADIUS:
            direction = 1 if next_side > side else -1
            score += 1.1 if heading != direction else .65
            heading = direction
            turned = False
        return _FlightPoint(point, node, score, node.count+1, heading, (vx, vy), acceleration,
                            node.traveled+speed*dt, protected, roi, node.start, turned)

    def update(self, index, candidates):
        if self.best is not None and index-self.best.point.frame_index > _MAX_MISSING+1:
            self.rallies.append(self.best)
            restart = self.best.point.frame_index+_MAX_MISSING+2
            self.active = [node for node in self.active if node.start >= restart]
            self.best = None
        live = [p for p in self.active if index-p.point.frame_index <= _MAX_MISSING+1]
        current = []
        for (x, y), rank, protected, roi in sorted(candidates, key=lambda item: item[1])[:18]:
            point = BallPoint(int(index), float(x), float(y))
            extensions = [self._extend(node, point, rank, protected, roi) for node in live]
            extensions = sorted((node for node in extensions if node is not None),
                                key=lambda node: node.score, reverse=True)
            if extensions:
                current.append(extensions[0])
                alternate = next((node for node in extensions[1:] if
                                  math.dist(node.velocity, extensions[0].velocity) >= 3), None)
                if alternate is not None:
                    current.append(alternate)
            current.append(_FlightPoint(point, None, 1-.035*rank, 1, 0, None,
                                        self.gravity, 0., protected, roi, index))
        self.active = sorted(current+live, key=lambda p: p.score-.32*(index-p.point.frame_index),
                             reverse=True)[:36]
        for node in current:
            if node.count >= 2 and node.traveled >= 4 and (self.best is None or node.score > self.best.score):
                self.best = node

    def finish(self, width, height):
        points, recovered = [], 0
        for node in self.rallies + ([self.best] if self.best is not None else []):
            segment, roi = self._finish_rally(node, width, height)
            points.extend(segment)
            recovered += roi
        return points, recovered

    def _finish_rally(self, node, width, height):
        nodes = []
        while node is not None:
            nodes.append(node)
            node = node.previous
        nodes.reverse()
        nodes = self._drop_outliers(nodes)
        points = []
        for j, (a, b) in enumerate(zip(nodes, nodes[1:])):
            points.append(a.point)
            before = nodes[j-1].point if j else None
            after = nodes[j+2].point if j+2 < len(nodes) else None
            points.extend(self._interpolate(a.point, b.point, before, after, width, height))
        if nodes:
            points.append(nodes[-1].point)
        return points, sum(node.roi for node in nodes)

    def _drop_outliers(self, nodes):
        remove = set()
        for j, (a, b, c) in enumerate(zip(nodes, nodes[1:], nodes[2:]), start=1):
            if b.protected:
                continue
            p, q, r = a.point, b.point, c.point
            left, right = q.frame_index-p.frame_index, r.frame_index-q.frame_index
            if left+right > _MAX_MISSING+1:
                continue
            dx, dy = q.x-p.x, q.y-p.y
            ux, uy = r.x-q.x, r.y-q.y
            on_table = (self.table_polygon is None or len(self.table_polygon) < 4 or
                        cv2.pointPolygonTest(self.table_polygon, (float(q.x), float(q.y)), False) >= 0)
            if (on_table and dy > 1 and uy < -1 and dx*ux >= 0
                    and abs(q.y-self.table_y) < .055*self.scale):
                continue
            t = left/(left+right)
            smooth = p.x+(r.x-p.x)*t, p.y+(r.y-p.y)*t-self.gravity*left*right/2
            error = math.dist(smooth, (q.x, q.y))
            baseline = math.dist((p.x, p.y), (r.x, r.y))
            if error <= max(7, .027*self.scale, .35*baseline):
                continue
            before = nodes[j-2].point if j >= 2 else None
            after = nodes[j+2].point if j+2 < len(nodes) else None
            velocity = ((r.x-p.x)/(left+right), (r.y-p.y)/(left+right))
            if not (before and after):
                continue
            if max(math.dist(velocity, ((p.x-before.x)/(p.frame_index-before.frame_index),
                                        (p.y-before.y)/(p.frame_index-before.frame_index))),
                   math.dist(velocity, ((after.x-r.x)/(after.frame_index-r.frame_index),
                                        (after.y-r.y)/(after.frame_index-r.frame_index)))) < max(7, .025*self.scale):
                remove.add(j)
        return [node for j, node in enumerate(nodes) if j not in remove]

    def _interpolate(self, a, b, before, after, width, height):
        gap = b.frame_index-a.frame_index
        if not 1 < gap <= _MAX_MISSING+1:
            return []
        vx, vy = (b.x-a.x)/gap, (b.y-a.y)/gap
        estimates = []
        for p, endpoint in ((before, a), (after, b)):
            if p is None:
                continue
            dt = p.frame_index-endpoint.frame_index
            ux, uy = (p.x-endpoint.x)/dt, (p.y-endpoint.y)/dt
            ay = 2*(uy-vy)/(dt + (-gap if dt < 0 else gap))
            if abs(dt) <= _MAX_MISSING+1 and ux*vx >= 0 and abs(ay) <= max(8, 5*self.gravity):
                estimates.append(ay)
        ay = float(np.median(estimates)) if estimates else self.gravity
        points = []
        for dt in range(1, gap):
            x, y = a.x+vx*dt, a.y+vy*dt + .5*ay*dt*(dt-gap)
            if 0 <= x < width and 0 <= y < height:
                points.append(BallPoint(int(a.frame_index+dt), float(x), float(y), predicted=True))
        return points


def _distinct_frames(frames):
    """一组近重复画面只保留首帧观测，其余帧号保留给缺口插值。"""
    previous = None
    end = 0
    for index, _, image in frames:
        if previous is not None:
            i, first = previous
            if first.shape == image.shape and cv2.norm(first, image, cv2.NORM_INF) <= 12:
                end = index
                continue
            yield i, first, image, end-i
        previous = index, image
        end = index
    if previous is not None:
        i, first = previous
        yield i, first, None, end-i


def track_ball(path, sequence, table=None, detector=None, *, court=None, players=None,
               config=None, info=None, frame_span=None, progress_callback=None, crop_rect=None):
    """使用调用方提供的检测器。省略检测器时沿用旧的 CPU 默认行为。"""
    detector = MotionDetector() if detector is None else detector
    config = config or ComputeConfig()
    players = {1: sequence} if players is None else players
    diagnostics = BallDiagnostics()
    batch_detect = getattr(detector, "detect_batch", None)
    roi_detect = getattr(detector, "detect_roi", None) if config.ball_roi_zoom else None
    cpu_motion = isinstance(detector, MotionDetector)
    supplement = getattr(detector, "device", "cpu") == "gpu"
    motion = detector._motion if cpu_motion else _MotionHistory()
    search = None
    if frame_span is not None:
        from .video import read_video_range
        source = (read_video_range(path, frame_span.start_frame, frame_span.end_frame)
                  if crop_rect is None else
                  read_video_range(path, frame_span.start_frame, frame_span.end_frame,
                                   crop_rect=crop_rect))
        total_frames = len(frame_span) if progress_callback is not None else 0
    else:
        source = read_video(path) if crop_rect is None else read_video(path, crop_rect=crop_rect)
        total_frames = 0
        if progress_callback is not None:
            try:
                from .video import probe_video
                total_frames = probe_video(path).frame_count
            except Exception:
                total_frames = 0
    started = perf_counter()
    if progress_callback is not None:
        progress_callback(ProgressUpdate(0.0, "GPU/CPU 姿态估计与球路追踪", "开始球路追踪", 0,
                                         total_frames, 0.0, None))
    with closing(source):
        local = ((i, i / sequence.fps, image) for i, (_, _, image) in enumerate(source))
        # 自定义逐帧检测器沿用逐帧输入契约。内置运动分支依赖不同的画面。
        frames = (_distinct_frames(local) if cpu_motion or supplement else
                  ((i, image, None, 0) for i, _, image in local))
        while batch := list(islice(frames, config.batch_size if batch_detect else 1)):
            images = [image for _, image, _, _ in batch]
            if cpu_motion:
                detections = [detector.detect(images[0], batch[0][2])]
            else:
                detections = batch_detect(images) if batch_detect else [detector.detect(images[0])]
            for (index, image, following, repeats), candidates in zip(batch, detections, strict=True):
                h, w = image.shape[:2]
                if search is None:
                    calibration = _court_calibration(table, court, w, h, image)
                    net_line = _net_line(court, calibration)
                    regions = _PlayerRegions(players, court, (w, h), net_line, sequence.fps)
                    filters = _CandidateFilter(_envelope(court, w, h, len(players)), regions, diagnostics)
                    table_polygon = (getattr(court, "table_polygon", None)
                                     if getattr(court, "source", "") == "manual" else None)
                    search = _FlightSearch(w, h, sequence.fps, calibration, net_line,
                                           table_polygon)
                if cpu_motion:
                    diagnostics.static_rejected += detector._static_rejected
                else:
                    motion.update(image, following if supplement else None)
                diagnostics.total_frames += 1+repeats
                filters.frame(index, image, motion)
                filters.add(candidates)
                if supplement:
                    filters.add(_bright_streaks(image, motion.brighter), rank=1, moving=True)
                if roi_detect is not None:
                    center = next(search.predictions(index, w, h), None)
                    radius = max(12., min(h, w)*.085)
                    if center is not None:
                        def near(xy):
                            return math.dist(center, xy) <= radius
                        if not any(near(xy) for xy, *_ in filters.accepted):
                            filters.add(roi_detect(image, center), near=near, roi=True)
                search.update(index, filters.finish())
            if progress_callback is not None:
                current = diagnostics.total_frames
                elapsed = max(perf_counter() - started, 1e-9)
                speed = current / elapsed
                eta = ((total_frames - current) / speed
                       if total_frames and speed > 0 else None)
                percent = 100.0 * current / total_frames if total_frames else 0.0
                progress_callback(ProgressUpdate(min(100.0, max(0.0, percent)),
                                                 "GPU/CPU 姿态估计与球路追踪",
                                                 f"球路已处理 {current} / {total_frames} 帧" if total_frames
                                                 else f"球路已处理 {current} 帧",
                                                 current, total_frames, speed, eta))
    if frame_span is not None and diagnostics.total_frames != len(frame_span):
        raise RuntimeError("追球选区解码不完整")
    if search is None:
        track = BallTrack(diagnostics=diagnostics)
    else:
        points, diagnostics.roi_recovered = search.finish(w, h)
        diagnostics.detected_frames = sum(not p.predicted for p in points)
        track = analyze_track(points, sequence.fps, h, calibration, net_line=net_line,
                              event_gap=_MAX_MISSING+1,
                              table_polygon=(getattr(court, "table_polygon", None)
                                             if getattr(court, "source", "") == "manual" else None))
        track.diagnostics = diagnostics
    if info is not None:
        info["ball_diagnostics"] = {**asdict(diagnostics), "detection_rate": diagnostics.detection_rate}
        info["fp16_active"] = bool(info.get("fp16_active") or getattr(detector, "fp16_active", False))
    if progress_callback is not None:
        current = diagnostics.total_frames
        elapsed = max(perf_counter() - started, 1e-9)
        progress_callback(ProgressUpdate(100.0, "GPU/CPU 姿态估计与球路追踪", "球路追踪完成",
                                         current, total_frames or current, current / elapsed, 0.0))
    return track


def _confirmed_track(points, fps, h, calibration):
    # 去除单帧闪烁及其外推，孤立噪点不进入球路统计。
    seen = {p.frame_index for p in points if not p.predicted}
    confirmed = {i for i in seen if i-1 in seen or i+1 in seen}
    points = [p for p in points if p.frame_index in confirmed or
              (p.predicted and any(p.frame_index-j in confirmed for j in range(1, 4)))]
    return analyze_track(points, fps, h, calibration)


def analyze_track(points, fps, height, calibration, *, net_line=None, event_gap=1,
                  table_polygon=None):
    track = BallTrack(points=points, calibration=calibration)
    net, top = calibration["net_x"], calibration["net_top_y"]
    scale = 2.74 / calibration["length_px"]
    speeds = []
    measured = [p for p in points if not p.predicted]
    for a, b in zip(measured, measured[1:]):
        dt = b.frame_index-a.frame_index
        if not 1 <= dt <= event_gap:
            continue
        b.speed_px_s = float(math.hypot(b.x-a.x, b.y-a.y) * fps / dt)
        speeds.append(b.speed_px_s)
        s, u = (net_line(a.x, a.y), net_line(b.x, b.y)) if net_line else (a.x-net, b.x-net)
        if min(s, u) <= 0 < max(s, u):
            t = -s/(u-s)
            clearance = top - (a.y + (b.y-a.y)*t)
            track.crossings.append(dict(frame=int(a.frame_index + int(t*dt+.5)),
                                        height_normalized=float(clearance/height),
                                        height_cm=float(clearance*scale*100)))
    if speeds:
        track.speed_px_s = float(np.mean(speeds))
        track.speed_m_s = float(track.speed_px_s * scale)
    for a, b, c in zip(measured, measured[1:], measured[2:]):
        left, right = b.frame_index-a.frame_index, c.frame_index-b.frame_index
        if not (1 <= left <= event_gap and 1 <= right <= event_gap):
            continue
        dx, dy = (b.x-a.x)/left, (b.y-a.y)/left
        u, v = (c.x-b.x)/right, (c.y-b.y)/right
        if min(math.hypot(dx, dy), math.hypot(u, v)) < 1:
            continue
        polygon = None
        if table_polygon and len(table_polygon) == 4:
            candidate = np.asarray(table_polygon, dtype=np.float32)
            slopes = [abs(candidate[(i + 1) % 4, 1] - candidate[i, 1]) for i in (0, 2)]
            if max(slopes) > .02 * max(height, calibration["length_px"]):
                polygon = candidate
        on_table = (polygon is None or
                    cv2.pointPolygonTest(polygon, (float(b.x), float(b.y)), False) >= 0)
        if (on_table and dy > 1 and v < -1
                and abs(b.y-calibration["table_y"]) < height*.055 and dx*u >= 0):
            track.bounces.append(int(b.frame_index))
        elif dx*u < 0 and dx*u + dy*v < 0:
            track.turns.append(int(b.frame_index))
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
        a, b, c = [by_frame.get(j) for j in (i-1, i, i+1)]
        if any(p is None or p.predicted for p in (a, b, c)):
            continue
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
