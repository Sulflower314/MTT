"""侧视乒乓球追踪与二维运动估计，所有点均用像素坐标。"""

import math
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from .models import BallPoint, BallTrack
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
    def detect(self, image: np.ndarray) -> list[tuple[float, float]]:
        """返回本帧候选球心，按置信度降序排列。"""
        ...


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


def track_ball(path, sequence, table=None, detector=None):
    w, h, fps = sequence.width, sequence.height, sequence.fps
    detector = detector or MotionDetector()
    points = []
    for i, _, image in read_video(path):
        if i == 0:
            calibration = (table or TableConfig()).resolve(w, h, image)
            tracker = BallFilter(w, 9.81 * calibration["length_px"] / 2.74 / fps**2)
        point = tracker.update(i, detector.detect(image))
        if point:
            points.append(point)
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
