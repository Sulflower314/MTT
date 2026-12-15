"""按持拍手速度峰值分拍，用相对肩线的横向挥动方向分类。"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .models import PoseSequence, Stroke


class StrokeClassifier(Protocol):
    def classify(self, sequence: PoseSequence, stroke: Stroke) -> str: ...


@dataclass
class SegmentationConfig:
    side: str = "auto"
    min_speed: float = 0.35
    min_interval: float = 0.36
    backswing: float = 0.40
    follow_through: float = 0.35
    classifier: StrokeClassifier | None = None


def _track(sequence, side):
    # 有髋部时扣除躯干平移，减少步法导致的误检。
    xy = np.full((len(sequence.frames), 2), np.nan)
    hips = np.full_like(xy, np.nan)
    for i, frame in enumerate(sequence.frames):
        wrist = frame.point(f"{side}_wrist")
        if wrist:
            xy[i] = wrist.x, wrist.y
        a, b = frame.point("left_hip"), frame.point("right_hip")
        if a and b:
            hips[i] = (a.x + b.x) / 2, (a.y + b.y) / 2
    if np.isfinite(hips[:, 0]).mean() > 0.7:
        xy -= hips
    return xy


def _speed(xy, fps):
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) * fps
    speed = np.r_[0, np.nan_to_num(speed)]
    return gaussian_filter1d(speed, max(.55, fps * .035))


def active_side(sequence):
    def activity(side):
        speed = _speed(_track(sequence, side), sequence.fps)
        return np.sum(np.minimum(speed, 4) ** 2)
    return max(("right", "left"), key=activity)


def classify_stroke(sequence: PoseSequence, stroke: Stroke) -> str:
    side = stroke.active_side or active_side(sequence)
    opposite = "left" if side == "right" else "right"
    positions = []
    for frame in sequence.frames[stroke.start_frame:stroke.end_frame + 1]:
        wrist = frame.point(f"{side}_wrist")
        near, far = frame.point(f"{side}_shoulder"), frame.point(f"{opposite}_shoulder")
        if not (wrist and near and far) or abs(near.x - far.x) < .025:
            continue
        # 朝持拍侧为正，镜像、左手持拍时也沿用同一规则。
        positions.append((wrist.x - (near.x + far.x) / 2) / (near.x - far.x))
    if len(positions) < 3:
        return "other"
    k = max(1, len(positions) // 4)
    start, end = np.median(positions[:k]), np.median(positions[-k:])
    if start > .12 and start - end > .25:
        return "forehand"
    if start < .25 and end - start > .25:
        return "backhand"
    return "other"


def segment_strokes(sequence: PoseSequence, config: SegmentationConfig | None = None) -> list[Stroke]:
    cfg = config or SegmentationConfig()
    fps = sequence.fps
    n = len(sequence.frames)
    if n < 3:
        return []
    if fps <= 0 or cfg.side not in {"auto", "left", "right"}:
        raise ValueError("请检查帧率与持拍侧")
    side = active_side(sequence) if cfg.side == "auto" else cfg.side
    xy = _track(sequence, side)
    speed = _speed(xy, fps)
    peaks, _ = find_peaks(speed, height=cfg.min_speed, distance=max(1, fps * cfg.min_interval),
                          prominence=cfg.min_speed * .55)
    valid = np.isfinite(xy[:, 0])
    peaks = [int(i) for i in peaks if valid[i-1:i+2].all()]
    strokes = []
    for j, p in enumerate(peaks):
        lo = (peaks[j-1] + p) // 2 + 1 if j else 0
        hi = (p + peaks[j+1]) // 2 if j + 1 < len(peaks) else n - 1
        lo = max(lo, p - round(cfg.backswing * fps))
        hi = min(hi, p + round(cfg.follow_through * fps))
        # 在峰两侧找到速度降到峰值 15% 的位置或最近的局部谷底。
        a = b = p
        threshold = speed[p] * .15
        while a > lo and speed[a] > threshold and speed[a-1] <= speed[a] and valid[a-1]:
            a -= 1
        while b < hi and speed[b] > threshold and speed[b+1] <= speed[b] and valid[b+1]:
            b += 1
        if a >= p or b <= p:
            continue
        if np.linalg.norm(xy[b] - xy[a]) < .035:
            continue
        phases = {"backswing": (a, p-1), "impact": (p, p), "follow_through": (p+1, b)}
        stroke = Stroke(a, p, b, phases, active_side=side)
        classify = cfg.classifier.classify if cfg.classifier else classify_stroke
        stroke.label = classify(sequence, stroke)
        strokes.append(stroke)
    return strokes


def refine_impacts(sequences, strokes_by_player, track):
    """按球腕距离分配折点，每个折点和每一拍最多匹配一次。"""
    points = {p.frame_index: p for p in track.points if not p.predicted}
    candidates = []
    for number, strokes in strokes_by_player.items():
        seq = sequences[number]
        for n, stroke in enumerate(strokes):
            for i in track.turns:
                if not stroke.start_frame < i < stroke.end_frame or i not in points:
                    continue
                if abs(stroke.raw_impact_frame-i) > max(2, round(seq.fps * .18)):
                    continue
                wrist = seq.frames[i].point(f"{stroke.active_side}_wrist")
                if wrist:
                    distance = np.hypot(wrist.x*seq.width-points[i].x, wrist.y*seq.height-points[i].y)
                    if distance <= .11*min(seq.width, seq.height):
                        candidates.append((distance, i, number, n))
    swings = []
    for _, i, number, n in sorted(candidates):
        stroke = strokes_by_player[number][n]
        if i in track.contacts or stroke.impact_source == "ball_contact":
            continue
        track.contacts[i] = number
        stroke.impact_frame = i
        stroke.impact_source = "ball_contact"
        stroke.phases = {"backswing": (stroke.start_frame, i-1), "impact": (i, i),
                         "follow_through": (i+1, stroke.end_frame)}
        before, after = [sequences[number].frames[j].point(f"{stroke.active_side}_wrist")
                         for j in (i-1, i+1)]
        if before and after:
            swings.append(before.y - after.y)
    return swings
