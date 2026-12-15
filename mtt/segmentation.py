"""按持拍手的速度和位移分拍，并结合身体朝向分类。"""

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
    min_displacement: float = 0.035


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
    if len(sequence.frames) < 2 or not np.isfinite(sequence.fps) or sequence.fps <= 0:
        return "right"

    def activity(side):
        speed = _speed(_track(sequence, side), sequence.fps)
        return np.sum(np.minimum(speed, 4) ** 2)
    return max(("right", "left"), key=activity)


def _endpoints(values):
    k = max(1, len(values) // 4)
    return np.median(values[:k], axis=0), np.median(values[-k:], axis=0)


def _classify_across_body(positions):
    start, end = _endpoints(positions)
    if start > .12 and start - end > .25:
        return "forehand"
    if start < .25 and end - start > .25:
        return "backhand"
    return "other"


def classify_stroke(sequence: PoseSequence, stroke: Stroke) -> str:
    side = stroke.active_side or active_side(sequence)
    opposite = "left" if side == "right" else "right"
    lateral, depth, profile = [], [], []
    for frame in sequence.frames[stroke.start_frame:stroke.end_frame + 1]:
        wrist = frame.point(f"{side}_wrist")
        near, far = frame.point(f"{side}_shoulder"), frame.point(f"{opposite}_shoulder")
        if not (wrist and near):
            continue
        # 朝持拍侧为正，镜像、左手持拍时也沿用同一规则。
        if far and abs(near.x - far.x) >= .025:
            lateral.append((wrist.x - (near.x + far.x) / 2) / (near.x - far.x))
        elif far and abs(near.z - far.z) >= .04 and all(np.isfinite((wrist.z, near.z, far.z))):
            depth.append((wrist.z - (near.z + far.z) / 2) / (near.z - far.z))
        else:
            elbow = frame.point(f"{side}_elbow")
            if elbow:
                profile.append((wrist.x - near.x, wrist.x - elbow.x))

    minimum = max(3, (stroke.end_frame - stroke.start_frame + 2) // 2)
    for positions in (lateral, depth):
        if len(positions) >= minimum:
            return _classify_across_body(positions)
    if len(profile) >= minimum:
        # 纯侧面且无深度时，从挥动方向看手腕在引拍时位于肘前还是肘后。
        start, end = _endpoints(profile)
        travel = end[0] - start[0]
        direction = np.sign(travel)
        if abs(travel) >= .035 and (end[1] - start[1]) * direction >= .025:
            if start[1] * direction <= -.02 and end[1] * direction >= .01:
                return "forehand"
            if start[1] * direction >= .01:
                return "backhand"
    return "other"


def _stroke_candidates(speed, xy, fps, cfg):
    peaks, _ = find_peaks(speed, height=cfg.min_speed, prominence=cfg.min_speed * .55)
    valid = np.isfinite(xy).all(axis=1)
    for p in map(int, peaks):
        if not valid[p-1:p+2].all():
            continue
        lo = max(0, p - round(cfg.backswing * fps))
        hi = min(len(speed) - 1, p + round(cfg.follow_through * fps))
        a = b = p
        threshold = speed[p] * .15
        while a > lo and speed[a] > threshold and speed[a-1] <= speed[a] and valid[a-1]:
            a -= 1
        while b < hi and speed[b] > threshold and speed[b+1] <= speed[b] and valid[b+1]:
            b += 1
        if a == p or b == p or np.linalg.norm(xy[b] - xy[a]) < cfg.min_displacement:
            continue
        steps = np.linalg.norm(np.diff(xy[a:b+1], axis=0), axis=1)
        # 单帧定位跳变可能同时越过速度和位移门限。
        if steps.max() <= .85 * steps.sum():
            yield a, p, b


def segment_strokes(sequence: PoseSequence, config: SegmentationConfig | None = None) -> list[Stroke]:
    cfg = config or SegmentationConfig()
    fps = sequence.fps
    n = len(sequence.frames)
    if n < 3:
        return []
    if not np.isfinite(fps) or fps <= 0 or cfg.side not in {"auto", "left", "right"}:
        raise ValueError("请检查帧率与持拍侧")
    side = active_side(sequence) if cfg.side == "auto" else cfg.side
    xy = _track(sequence, side)
    speed = _speed(xy, fps)
    candidates = sorted(_stroke_candidates(speed, xy, fps, cfg), key=lambda item: -speed[item[1]])
    accepted = []
    cooldown = max(1, fps * cfg.min_interval)
    # 先淘汰位移不足的候选，再用冷却时间从相邻候选中保留更强峰。
    for candidate in candidates:
        if all(abs(candidate[1] - peak) >= cooldown for _, peak, _ in accepted):
            accepted.append(candidate)
    strokes = []
    classify = cfg.classifier.classify if cfg.classifier else classify_stroke
    for a, p, b in sorted(accepted, key=lambda item: item[1]):
        if strokes:
            a = max(a, strokes[-1].end_frame + 1)
        if a >= p:
            continue
        phases = {"backswing": (a, p-1), "impact": (p, p), "follow_through": (p+1, b)}
        stroke = Stroke(a, p, b, phases, active_side=side)
        stroke.label = classify(sequence, stroke)
        strokes.append(stroke)
    return strokes


def refine_impacts(sequences, strokes_by_player, track):
    """按球腕距离分配折点，每个折点和每一拍最多匹配一次。"""
    if track is None:
        return []
    points = {p.frame_index: p for p in track.points if not p.predicted and np.isfinite((p.x, p.y)).all()}
    candidates = []
    for number, strokes in strokes_by_player.items():
        seq = sequences[number]
        for n, stroke in enumerate(strokes):
            if stroke.active_side not in {"left", "right"}:
                continue
            for i in track.turns:
                if not (stroke.start_frame < i < stroke.end_frame and 0 < i < len(seq.frames) - 1
                        and i in points):
                    continue
                if abs(stroke.raw_impact_frame-i) > max(2, round(seq.fps * .18)):
                    continue
                frame = seq.frames[i]
                width, height = seq.width or frame.width, seq.height or frame.height
                wrist = frame.point(f"{stroke.active_side}_wrist")
                if wrist and width > 0 and height > 0:
                    distance = np.hypot(wrist.x*width-points[i].x, wrist.y*height-points[i].y)
                    if distance <= .11*min(width, height):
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
