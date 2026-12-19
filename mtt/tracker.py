"""球员身份关联、主对打者筛选和锚点选人预览。"""

from contextlib import closing, nullcontext
from dataclasses import dataclass, field
from itertools import combinations, islice
from math import isfinite

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .models import ComputeConfig, PlayerClothingProfile, PoseFrame, PoseSequence, PreviewAnchor


_TORSO = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
_KNEES = ("left_knee", "right_knee")
_RECONNECT_SECONDS = 1.8
_LOCK_SAMPLES = 3
_INVALID_COST = 1e4


def translate_point(point, crop_rect):
    """把原片像素点转换为裁剪画布局部坐标。"""
    if crop_rect is None or point is None:
        return point
    return float(point[0] - crop_rect[0]), float(point[1] - crop_rect[1])


def translate_rect(rect, crop_rect, width=None, height=None):
    """平移并裁剪原片矩形到局部画布，空交集返回 None。"""
    if rect is None:
        return None
    if crop_rect is None:
        values = tuple(float(v) for v in rect)
    else:
        cx1, cy1, cx2, cy2 = crop_rect
        x1, y1, x2, y2 = rect
        x1, y1 = max(cx1, x1), max(cy1, y1)
        x2, y2 = min(cx2, x2), min(cy2, y2)
        if x1 >= x2 or y1 >= y2:
            return None
        values = (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1)
    if width is not None and height is not None:
        x1, y1, x2, y2 = values
        values = (max(0., min(float(width), x1)), max(0., min(float(height), y1)),
                  max(0., min(float(width), x2)), max(0., min(float(height), y2)))
        if values[0] >= values[2] or values[1] >= values[3]:
            return None
    return values


def translate_polygon(polygon, crop_rect, width=None, height=None):
    """平移多边形顶点，顶点顺序保持不变。"""
    if not polygon:
        return []
    points = [translate_point(point, crop_rect) for point in polygon]
    if width is None or height is None:
        return points
    return [(max(0., min(float(width), x)), max(0., min(float(height), y)))
            for x, y in points]


def fuse_keyframe_polygons(keyframes, *, scene_id=None, moving=False):
    """按机位融合关键帧的四点台网标定。

    手动帧优先，固定机位逐顶点取中位数，移动机位返回按时间排序的分段几何。
    """
    selected = [item for item in (keyframes or [])
                if scene_id is None or getattr(item, "scene_id", None) in (None, scene_id)]
    if not selected:
        return [] if moving else {}

    def polygon(name, rows):
        manual = [row for row in rows if getattr(row, "source", "manual") == "manual"]
        rows = manual or rows
        values = [getattr(row, name, None) for row in rows]
        values = [value for value in values if value and len(value) == 4]
        if not values:
            return None
        result = np.median(np.asarray(values, dtype=np.float32), axis=0)
        return [tuple(map(float, point)) for point in result]

    if moving and len({getattr(item, "frame_index", 0) for item in selected}) >= 2:
        return [{"frame_index": int(getattr(item, "frame_index", 0)),
                 "time_sec": float(getattr(item, "time_sec", 0.)),
                 "table_polygon": polygon("table_polygon", [item]),
                 "net_polygon": polygon("net_polygon", [item])}
                for item in sorted(selected, key=lambda item: getattr(item, "frame_index", 0))]
    return {"table_polygon": polygon("table_polygon", selected),
            "net_polygon": polygon("net_polygon", selected),
            "frame_index": int(np.median([getattr(item, "frame_index", 0) for item in selected]))}


def keyframe_geometry_at(keyframes, frame_index, *, scene_id=None):
    """取得移动机位在指定帧最近的台网几何。"""
    rows = [item for item in (keyframes or [])
            if scene_id is None or getattr(item, "scene_id", None) in (None, scene_id)]
    if not rows:
        return {}
    item = min(rows, key=lambda value: abs(getattr(value, "frame_index", 0) - frame_index))
    return {"table_polygon": [tuple(point) for point in (getattr(item, "table_polygon", None) or ())],
            "net_polygon": [tuple(point) for point in (getattr(item, "net_polygon", None) or ())],
            "frame_index": int(getattr(item, "frame_index", 0))}


def merge_keyframe_player_anchors(keyframes, *, scene_id=None):
    """合并多个关键帧的锁人框、中心和衣着模板。"""
    selected = [item for item in (keyframes or [])
                if scene_id is None or getattr(item, "scene_id", None) in (None, scene_id)]
    boxes, centers, handedness, clothing = {}, {}, {}, {}
    samples = {}
    for item in selected:
        for number, rect in (getattr(item, "player_boxes", None) or {}).items():
            samples.setdefault(int(number), []).append(tuple(float(v) for v in rect))
        for number, side in (getattr(item, "handedness", None) or {}).items():
            if side in ("left", "right"):
                handedness[int(number)] = side
        for number, profile in (getattr(item, "clothing", None) or {}).items():
            if profile is not None:
                clothing[int(number)] = profile
    for number, values in samples.items():
        rect = np.median(np.asarray(values, dtype=np.float32), axis=0)
        boxes[number] = tuple(map(float, rect))
        centers[number] = ((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2)
    return {"boxes": boxes, "centers": centers, "handedness": handedness, "clothing": clothing}


def parse_players(value):
    if value == "all":
        return None
    parts = str(value).split(",")
    if any(not x.strip().isdecimal() or int(x) < 1 for x in parts):
        raise ValueError("球员编号应为 all 或以逗号分隔的正整数")
    return sorted(set(map(int, parts)))


def _geometry(pose, court=None):
    torso = [pose.point(name) for name in _TORSO]
    points = np.array([(p.x, p.y) for p in torso if p], dtype=np.float32)
    if len(points) < 3:
        return None
    center = points.mean(axis=0)
    if not (.035 < center[0] < .965 and .05 < center[1] < .95):
        return None
    visible = np.array([(p.x, p.y) for p in pose.landmarks
                        if p.visibility >= .5 and 0 <= p.x <= 1 and 0 <= p.y <= 1],
                       dtype=np.float32)
    min_height, min_torso = .14, .055
    if court is not None:
        min_height, min_torso = (.08, .028) if court.orientation == "end" else (.11, .04)
    if len(visible) < 3 or np.ptp(visible[:, 1]) < min_height or np.ptp(points[:, 1]) < min_torso:
        return None
    return center, np.array([visible.min(axis=0), visible.max(axis=0)]), points


def _sorted_candidates(poses, court):
    candidates = []
    for pose in poses:
        geometry = _geometry(pose, court)
        if geometry is not None:
            center, box, torso = geometry
            candidates.append(_Candidate(pose, center, box, torso))
    return sorted(candidates, key=lambda candidate: (candidate.center[0], candidate.center[1]))


def _legacy_appearance(image, torso):
    h, w = image.shape[:2]
    inset = .25 * np.ptp(torso, axis=0)
    bounds = np.array([torso.min(0) + inset, torso.max(0) - inset])
    (x, y), (u, v) = (np.clip(bounds, 0, 1) * [w, h]).astype(int)
    if x >= u or y >= v:
        return None
    hsv = cv2.cvtColor(image[y:v, x:u], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, None).ravel()


def _clothing_histogram(image, top, bottom, start, end):
    # 沿肩、髋、膝之间的中间条带采样，减少背景和手臂干扰。
    near = (1 - start) * top + start * bottom
    far = (1 - end) * top + end * bottom
    polygon = [edge[a] * .78 + edge[b] * .22
               for edge, a, b in ((near, 0, 1), (near, 1, 0), (far, 1, 0), (far, 0, 1))]
    h, w = image.shape[:2]
    pixels = np.rint(np.clip(polygon, 0, 1) * [w - 1, h - 1]).astype(np.int32)
    x, y, rw, rh = cv2.boundingRect(pixels)
    if min(rw, rh) < 3 or cv2.contourArea(pixels) < 12:
        return None
    mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillConvexPoly(mask, pixels - np.array([x, y], dtype=np.int32), 255)
    hsv = cv2.cvtColor(image[y:y + rh, x:x + rw], cv2.COLOR_BGR2HSV)
    hsv[:, :, 0][hsv[:, :, 1] < 48] = 0
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, [18, 4, 4], [0, 180, 0, 256, 0, 256])
    # H 首尾相邻，平滑相邻区间减轻曝光和量化误差。
    hist = .8 * hist + .1 * np.roll(hist, 1, axis=0) + .1 * np.roll(hist, -1, axis=0)
    return (hist / hist.sum()).ravel()


def _clothing(image, pose):
    points = [pose.point(name) for name in (*_TORSO, *_KNEES)]
    rows = []
    for left, right in zip(points[::2], points[1::2]):
        row = None
        if left is not None and right is not None:
            row = np.array(sorted(((left.x, left.y), (right.x, right.y))))
        rows.append(row)
    shoulders, hips, knees = rows
    upper = lower = None
    if shoulders is not None and hips is not None and hips[:, 1].mean() > shoulders[:, 1].mean():
        upper = _clothing_histogram(image, shoulders, hips, .18, .78)
    if hips is not None and knees is not None and knees[:, 1].mean() > hips[:, 1].mean():
        lower = _clothing_histogram(image, hips, knees, .12, .62)
    confident = all(p is not None and p.visibility >= .75 and 0 <= p.x <= 1 and 0 <= p.y <= 1
                    for p in points)
    return (upper, lower), confident


def _clothing_distance(profile, clothing):
    total = weight = 0.
    for expected, observed, part_weight in zip(profile, clothing, (.55, .45)):
        if expected is not None and observed is not None:
            # 直方图交集对高光与阴影偏移过敏，使用归一化直方图的巴氏系数。
            similarity = float(np.sqrt(expected * observed).sum())
            total += part_weight * max(0., 1 - similarity)
            weight += part_weight
    return float(total / weight) if weight else None


def _face_distance(a, b):
    if a is None or b is None:
        return None
    return min(1., float(np.linalg.norm(np.subtract(a, b))))


def _iou(a, b):
    intersection = np.prod(np.maximum(0, np.minimum(a[1], b[1]) - np.maximum(a[0], b[0])))
    return intersection / max(1e-8, np.prod(a[1] - a[0]) + np.prod(b[1] - b[0]) - intersection)


def _overlap(a, b):
    intersection = np.prod(np.maximum(0, np.minimum(a[1], b[1]) - np.maximum(a[0], b[0])))
    return intersection / max(1e-8, min(np.prod(a[1] - a[0]), np.prod(b[1] - b[0])))


def _kalman(position):
    # 每轴的状态是位置、速度，测量只有位置。
    kalman = cv2.KalmanFilter(2, 1, 0, cv2.CV_32F)
    kalman.measurementMatrix = np.array([[1, 0]], dtype=np.float32)
    kalman.measurementNoiseCov = np.array([[.00005]], dtype=np.float32)
    kalman.errorCovPost = np.diag(np.array([.00005, .003], dtype=np.float32))
    kalman.statePost = np.array([[position], [0]], dtype=np.float32)
    return kalman


@dataclass
class _Candidate:
    pose: PoseFrame
    center: np.ndarray
    box: np.ndarray
    torso: np.ndarray
    legacy_color: np.ndarray | None = None
    clothing: tuple = (None, None)
    confident: bool = False
    face: np.ndarray | None = None
    covered: bool = False


@dataclass
class _Track:
    center: np.ndarray
    box: np.ndarray
    last: int
    predicted_at: int
    filters: tuple
    profile: PlayerClothingProfile = field(default_factory=PlayerClothingProfile)
    anchor: tuple | None = None
    legacy_color: np.ndarray | None = None
    face: np.ndarray | None = None

    def predict(self, index, horizon):
        # 长遮挡只在起始的一小段继续外推，后续由外观和扩大后的门限重接。
        step = min(index, self.last + horizon) - self.predicted_at
        if step <= 0:
            return np.array([kalman.statePost[0, 0] for kalman in self.filters])
        self.predicted_at += step
        transition = np.array([[1, step], [0, 1]], dtype=np.float32)
        noise_axis = np.array([step / 2, 1], dtype=np.float32)
        noise = np.outer(noise_axis, noise_axis) * (.000025 * step)
        predicted = []
        for kalman in self.filters:
            kalman.transitionMatrix = transition
            kalman.processNoiseCov = noise
            predicted.append(kalman.predict()[0, 0])
        return np.array(predicted)

    def correct(self, candidate, index):
        if self.predicted_at < index:
            # 运动已停止外推，重接时从实测位置重新估计速度。
            self.filters = tuple(_kalman(value) for value in candidate.center)
        else:
            for kalman, value in zip(self.filters, candidate.center):
                kalman.correct(np.array([[value]], dtype=np.float32))
        self.center, self.box = candidate.center, candidate.box
        self.last = self.predicted_at = index

    def learn_clothing(self, clothing):
        profile = self.profile
        upper, lower = clothing
        if upper is None or lower is None:
            return
        if profile.locked:
            if _clothing_distance(self.anchor, clothing) > .20:
                return
            rate = .008
        elif profile.samples and _clothing_distance((profile.upper, profile.lower), clothing) <= .28:
            rate = 1. / (profile.samples + 1)
        else:
            profile.upper, profile.lower, profile.samples = upper, lower, 1
            return
        profile.upper = (1 - rate) * profile.upper + rate * upper
        profile.lower = (1 - rate) * profile.lower + rate * lower
        profile.samples += 1
        if profile.samples == _LOCK_SAMPLES:
            profile.locked = True
            self.anchor = (profile.upper.copy(), profile.lower.copy())


class _TrackedFrame(dict):
    """帧仍可作普通字典使用，锁定状态随历史传给 stable_sequences。"""

    __slots__ = ("locked_ids", "profiles", "candidates")

    def __init__(self):
        super().__init__()
        self.locked_ids = ()
        self.profiles = {}
        self.candidates = ()


class PlayerTracker:
    def __init__(self, fps=30, enable_reid=False, face_hook=None, *, court=None):
        self.fps = fps
        self.enable_reid = enable_reid
        self.face_hook = face_hook
        self.court = court
        self.active = {}
        self.next_id = 1
        self.short_gap = max(3, round(.5 * fps))
        self.reconnect_gap = max(1, int(_RECONNECT_SECONDS * fps))

    def _motion_cost(self, track, candidate, predicted, index, *, frozen=False):
        gap = index - track.last
        height = track.box[1, 1] - track.box[0, 1]
        box_height = candidate.box[1, 1] - candidate.box[0, 1]
        if not .5 < box_height / height < 2:
            return _INVALID_COST
        radius = min(.25, max(.045, .18 * height) * (30 / self.fps)**.5 + .035 * (gap - 1))
        if gap > self.short_gap:
            radius = .42
        distance = np.linalg.norm(candidate.center - predicted)
        if distance > radius:
            return _INVALID_COST
        shifted_box = track.box + (predicted - track.center)
        cost = float(distance / radius + .35 * (1 - _iou(shifted_box, candidate.box)))
        if self.court is None:
            return cost
        profile = track.profile
        difference = _clothing_distance((profile.upper, profile.lower), candidate.clothing)
        if profile.locked and difference is not None:
            anchor_difference = _clothing_distance(track.anchor, candidate.clothing)
            difference = .65 * anchor_difference + .35 * difference
            # 单区不能单独支持长时间重接。
            if gap > self.short_gap and (any(part is None for part in candidate.clothing)
                                         or difference > .30):
                return _INVALID_COST
            continuous = (gap <= 2 and not candidate.covered and distance < .5 * radius
                          and _iou(shifted_box, candidate.box) > .42)
            if difference > (.68 if continuous and not frozen else .43) or (candidate.covered and difference > .32):
                return _INVALID_COST
            if all(part is not None for part in candidate.clothing):
                cost -= .25 * max(0., 1 - difference / .20)
        elif gap > self.short_gap:
            return _INVALID_COST
        if difference is not None:
            cost += (1.7 if profile.locked else .85) * difference
        elif profile.locked:
            cost += .12
        return cost

    def update(self, index, poses, image=None):
        candidates = _sorted_candidates(poses, self.court)
        for a, b in combinations(candidates, 2):
            if _overlap(a.box, b.box) > .18:
                a.covered = b.covered = True
        if image is not None:
            for candidate in candidates:
                if self.court is not None:
                    candidate.clothing, candidate.confident = _clothing(image, candidate.pose)
                elif self.enable_reid:
                    candidate.legacy_color = _legacy_appearance(image, candidate.torso)
                if self.enable_reid and self.face_hook is not None:
                    candidate.face = self.face_hook(image, candidate.pose)
        return self._associate(index, candidates)

    def _associate(self, index, candidates, *, seeds=None, frozen=False):
        self.active = {key: t for key, t in self.active.items()
                       if index - t.last <= (self.reconnect_gap if t.profile.locked else self.short_gap)}
        if seeds:
            seeded = _TrackedFrame()
            fixed = set()
            for key, candidate, clothing in seeds:
                filters = tuple(_kalman(value) for value in candidate.center)
                track = self.active[key] = _Track(candidate.center, candidate.box, index, index, filters)
                if all(part is not None for part in clothing):
                    track.profile = PlayerClothingProfile(*clothing, samples=1, locked=True)
                    track.anchor = clothing
                seeded[key] = candidate.pose
                fixed.add(id(candidate.pose))
            # 固定锚点观测，同时让已有轨迹处理同帧未占用的候选。
            reserved = {key: self.active.pop(key) for key in seeded}
            result = self._associate(index, [c for c in candidates if id(c.pose) not in fixed], frozen=True)
            self.active.update(reserved)
            result.update(seeded)
            return result

        ids = list(self.active)
        horizon = max(1, round(.35 * self.fps))
        predictions = [t.predict(index, horizon) for t in self.active.values()]
        recent_boxes = {key: t.box + (predicted - t.center)
                        for (key, t), predicted in zip(self.active.items(), predictions)
                        if index - t.last <= 2}
        costs = np.full((len(ids), len(candidates)), _INVALID_COST)
        for row, (track, predicted) in enumerate(zip(self.active.values(), predictions)):
            for col, candidate in enumerate(candidates):
                costs[row, col] = self._motion_cost(track, candidate, predicted, index, frozen=frozen)

        viable = costs < _INVALID_COST
        competing_rows = viable.sum(axis=0)
        competing_cols = viable.sum(axis=1)
        for row, col in zip(*np.where(viable)):
            track, candidate = self.active[ids[row]], candidates[col]
            if index - track.last <= 1 and competing_rows[col] == competing_cols[row] == 1:
                continue
            face = _face_distance(track.face, candidate.face)
            if track.legacy_color is not None and candidate.legacy_color is not None:
                diff = 1 - float(track.legacy_color @ candidate.legacy_color)
                costs[row, col] += .95 * (diff if face is None else .6 * diff + .4 * face)
            elif face is not None:
                costs[row, col] += .4 * face

        # 唯一的检测同时符合多条轨迹，代价相近时留空。
        ambiguous = set()
        for col, count in enumerate(competing_rows):
            rows = np.flatnonzero(viable[:, col])
            if count >= 2 and viable[rows].any(axis=0).sum() == 1:
                best, second = sorted(costs[rows, col])[:2]
                if second - best < .08:
                    ambiguous.add(col)
                    costs[:, col] = _INVALID_COST
        matches = {col: ids[row] for row, col in zip(*linear_sum_assignment(costs))
                   if costs[row, col] < _INVALID_COST}

        result = _TrackedFrame()
        if not frozen:
            result.candidates = candidates
        for col, candidate in enumerate(candidates):
            if col in ambiguous:
                continue
            key = matches.get(col)
            if key is None:
                if frozen:
                    continue
                key = self.next_id
                self.next_id += 1
                filters = tuple(_kalman(value) for value in candidate.center)
                track = self.active[key] = _Track(candidate.center, candidate.box, index, index, filters)
            else:
                track = self.active[key]
                track.correct(candidate, index)
            if competing_rows[col] <= 1 or track.legacy_color is None:
                track.legacy_color = candidate.legacy_color
            if candidate.face is not None and (not candidate.covered or track.face is None):
                track.face = candidate.face
            if not frozen and candidate.confident and not candidate.covered and competing_rows[col] <= 1:
                # 近期漏检的人仍可能遮挡当前样本，检查其预测框。
                covered = any(other_key != key and _overlap(candidate.box, box) > .18
                              for other_key, box in recent_boxes.items())
                if not covered:
                    track.learn_clothing(candidate.clothing)
            result[key] = candidate.pose
            if not frozen and (track.anchor is not None or track.profile.samples):
                result.profiles[key] = track.anchor or (track.profile.upper, track.profile.lower)
        result.locked_ids = tuple(key for key in result if self.active[key].profile.locked)
        return result


def _zone_scores(center, box, court):
    if not court.player_zones or court.width <= 0 or court.height <= 0:
        return np.empty(0)
    scale = np.array([court.width, court.height])
    zones = np.asarray(court.player_zones) / np.tile(scale, 2)
    lo, hi = zones[:, :2], zones[:, 2:]
    # 侧视优先使用躯干，远近视角兼顾身体落点和被台挡住的远侧。
    lower = np.array([center[0], box[1, 1]])
    references = (center, lower) if court.orientation == "side" else (lower, center)
    scores = []
    for point in references:
        distance = np.linalg.norm(np.maximum(0, np.maximum(lo - point, point - hi)), axis=1)
        centered = np.abs(point - (lo + hi) / 2) / np.maximum(hi - lo, .05)
        axis = 0 if court.orientation == "side" else 1
        scores.append(np.clip(1 - distance / .14 - .22 * centered[:, axis], 0, 1))
    return np.maximum(scores[0], .83 * scores[1])


def _wrist_offsets(pose, body_height, aspect):
    offsets = []
    for side in ("left", "right"):
        shoulder = pose.point(side + "_shoulder")
        wrist = pose.point(side + "_wrist")
        if shoulder and wrist:
            offsets.append(np.array([(wrist.x - shoulder.x) * aspect, wrist.y - shoulder.y])
                           / body_height)
        else:
            offsets.append(None)
    return offsets


def _activity(samples, fps, aspect, body_height):
    window = max(1, round(.35 * fps))
    seen_windows, active_windows = set(), set()
    comparisons = moving = 0
    previous = None
    for index, pose, _, _ in samples:
        offsets = _wrist_offsets(pose, body_height, aspect)
        if previous is not None:
            last, last_offsets = previous
            gap = index - last
            if gap <= max(1, round(.1 * fps)):
                speeds = [np.linalg.norm(a - b) * fps / gap for a, b in zip(offsets, last_offsets)
                          if a is not None and b is not None]
                if speeds:
                    comparisons += 1
                    seen_windows.add(index // window)
                    if .55 < max(speeds) < 12:
                        moving += 1
                        active_windows.add(index // window)
        previous = index, offsets
    if not comparisons:
        return 0.
    return (.7 * len(active_windows) / max(3, len(seen_windows))
            + .3 * min(1., moving / max(.2 * comparisons, .15 * fps)))


def _choose_players(stable, tracks, court, fps, width, height, frame_count, limit):
    if len(stable) <= 1 or (court is None and limit is None):
        return stable
    ranked = []
    confidence = float(np.clip(court.confidence, 0, 1)) if court is not None else 0.
    for key in stable:
        samples = tracks[key]
        presence = len(samples) / frame_count
        body_height = float(np.median([box[1, 1] - box[0, 1] for _, _, _, box in samples]))
        size = min(1., body_height / .48)
        activity = _activity(samples, fps, width / height if height else 1., body_height)
        zone, location = None, 0.
        if court is not None and court.player_zones and court.width > 0 and court.height > 0:
            zones = [_zone_scores(center, box, court) for _, _, center, box in samples]
            zones = np.asarray(zones)
            averages = zones.mean(axis=0)
            zone = int(np.argmax(averages))
            location = float(averages[zone])
        score = .35 * presence + .20 * size + .65 * activity + .48 * confidence * location
        ranked.append((score, key, zone, location, presence, activity))

    ranked.sort(key=lambda entry: (-entry[0], entry[1]))
    limit = limit if limit is not None else 2
    chosen, used_zones = [], set()
    reliable_zones = court is not None and court.confidence >= .55 and bool(court.player_zones)
    strong_activity = max(entry[5] for entry in ranked)
    for _, key, zone, location, presence, activity in ranked:
        if reliable_zones and (location < .38 or zone in used_zones):
            continue
        if presence < .14 and frame_count >= fps:
            continue
        if (chosen and frame_count >= fps and strong_activity >= .38 and activity < .10
                and (not reliable_zones or location < .73 or presence < .45)):
            continue
        chosen.append(key)
        used_zones.add(zone)
        if len(chosen) == limit:
            break
    if not chosen:
        chosen.append(ranked[0][1])
    return chosen


class TrackingIdentities:
    """跨片段保存固定衣着，位置仅在原机位用于续接。"""

    def __init__(self, anchor=None, preview_ids=()):
        self.anchor = anchor
        self.selected = tuple(preview_ids)
        self.templates = {}
        self.positions = {}
        self.local_ids = {}
        self.next_id = 1
        if anchor is not None:
            numbers = self.selected or anchor.ids
            self.next_id = max(numbers, default=0) + 1
            for number in numbers:
                profile = anchor.clothing.get(number)
                self.templates[number] = (profile.upper, profile.lower) if profile else (None, None)
                if number in anchor.centers and anchor.court.width > 0 and anchor.court.height > 0:
                    self.positions[anchor.scene_id, number] = (
                        np.asarray(anchor.centers[number]) / [anchor.court.width, anchor.court.height])


def _assign(costs, margin):
    """只接受两侧均有足够优势的一对一匹配。"""
    matches = []
    for row, col in zip(*linear_sum_assignment(costs)):
        cost = costs[row, col]
        if cost >= _INVALID_COST:
            continue
        alternatives = np.concatenate((np.delete(costs[row], col), np.delete(costs[:, col], row)))
        if np.any(alternatives < cost + margin):
            continue
        matches.append((row, col))
    return matches


def _anchor_tracks(tracks, templates, profiles, numbers, anchor, offset, fps, width, height):
    keys = list(tracks)
    costs = np.full((len(numbers), len(keys)), _INVALID_COST)
    observations = {}
    radius = max(1, round(.5 * fps))
    target = anchor.frame_index - offset
    scale = np.array([width, height])
    for row, number in enumerate(numbers):
        if number not in anchor.centers:
            continue
        center = np.asarray(anchor.centers[number]) / scale
        rect = anchor.boxes.get(number)
        box = np.reshape(rect, (2, 2)) / scale if rect is not None else None
        for col, key in enumerate(keys):
            difference = _clothing_distance(templates[number], profiles.get(key, (None, None)))
            for sample in tracks[key]:
                index, _, position, bounds = sample
                gap = abs(index - target)
                if gap > radius or (difference is not None and difference > .44):
                    continue
                distance = float(np.linalg.norm(position - center))
                if distance > .09 + .15 * gap / radius:
                    continue
                overlap = _iou(box, bounds) if box is not None else 0.
                cost = 2 * distance + .22 * (1 - overlap) + .18 * gap / radius
                cost += .65 * difference if difference is not None else .12
                if cost < costs[row, col]:
                    costs[row, col] = cost
                    observations[row, col] = sample
    return [(numbers[row], keys[col], observations[row, col]) for row, col in _assign(costs, .07)]


def _anchored_frames(history, matches, templates, fps, court):
    seeds = {}
    for number, _, (index, frame, center, box) in matches:
        candidate = next((c for c in getattr(history[index], "candidates", ()) if c.pose is frame),
                         _Candidate(frame, center, box, np.empty(0)))
        seeds.setdefault(index, []).append((number, candidate, templates[number]))
    output = [{} for _ in history]
    for direction in (1, -1):
        tracker = PlayerTracker(fps, court=court)
        start = min(seeds) if direction == 1 else max(seeds)
        stop = len(history) if direction == 1 else -1
        for step, index in enumerate(range(start, stop, direction)):
            candidates = getattr(history[index], "candidates", ())
            if not candidates and history[index]:
                candidates = _sorted_candidates(history[index].values(), court)
            output[index].update(tracker._associate(step, candidates, seeds=seeds.get(index), frozen=True))
    return output


def _continue_identities(identities, track_profiles, tracks, chosen, scene_id, limit, numbered):
    numbers = list(identities.templates)
    local = identities.local_ids.get(scene_id, ())
    keys = list(dict.fromkeys([*chosen, *track_profiles]))
    costs = np.full((len(numbers) + len(local), len(keys)), _INVALID_COST)
    candidates = numbers + list(local)
    for row, number in enumerate(candidates):
        expected = identities.templates.get(number, (None, None))
        position = identities.positions.get((scene_id, number))
        for col, key in enumerate(keys):
            observed = track_profiles.get(key, (None, None))
            if all(part is not None for part in (*expected, *observed)):
                distances = [_clothing_distance((a,), (b,)) for a, b in zip(expected, observed)]
                if max(distances) <= .36:
                    costs[row, col] = .55 * distances[0] + .45 * distances[1]
                continue
            if position is not None:
                center = tracks[key][0][2]
                distance = np.linalg.norm(position - center)
                if distance < .12:
                    costs[row, col] = .25 + distance
    continued = [(candidates[row], keys[col]) for row, col in _assign(costs, .08)]
    continued.sort()
    continued = continued[:limit]
    matched_numbers = {n for n, _ in continued}
    matched_keys = {key for _, key in continued}
    ambiguous = len(set(numbers) & matched_numbers) < min(limit, len(numbers))
    if not identities.selected:
        for key in chosen:
            if len(continued) >= limit:
                break
            if key in matched_keys:
                continue
            number = identities.next_id
            identities.next_id += 1
            continued.append((number, key))
            identities.local_ids.setdefault(scene_id, []).append(number)
    return continued if candidates else numbered, ambiguous


def stable_sequences(history, fps, width, height, *, court=None, max_players=None,
                     preview_ids=(), info=None, identities=None, scene_id=1, frame_offset=0,
                     scene_anchor=None):
    """选出主对打者，保留选人编号并按帧对齐实测姿态。"""
    tracks, locked, profiles = {}, set(), {}
    for index, frame in enumerate(history):
        locked.update(getattr(frame, "locked_ids", ()))
        profiles.update(getattr(frame, "profiles", {}))
        for key, pose in frame.items():
            geometry = _geometry(pose, court)
            if geometry is not None:
                tracks.setdefault(key, []).append((index, pose, *geometry[:2]))

    if preview_ids:
        first = history[0] if history else {}
        origins = sorted((key for key, samples in tracks.items() if key in first),
                         key=lambda key: tuple(tracks[key][0][2]))
        numbered = [(number, origins[number - 1]) for number in sorted(set(preview_ids))
                    if 1 <= number <= len(origins)]
    else:
        minimum = min(len(history), max(3, round(fps * .12)))
        if court is not None and len(history) == 3:
            minimum = 2
        stable = [key for key, samples in tracks.items() if len(samples) >= minimum]
        chosen = _choose_players(stable, tracks, court, fps, width, height, len(history), max_players)

        def position(key):
            return float(np.median([center[0] for _, _, center, _ in
                                    tracks[key][:max(3, round(fps * .3))]]))

        numbered = list(enumerate(sorted(chosen, key=position), 1))

    if identities is not None:
        anchor = identities.anchor
        limit = max_players or 2
        near = (anchor is not None and anchor.ids and scene_id == anchor.scene_id
                and frame_offset - .5 * fps <= anchor.frame_index < frame_offset + len(history) + .5 * fps)
        ambiguous = False
        if near:
            numbers = identities.selected or list(identities.templates)
            matches = _anchor_tracks(tracks, identities.templates, profiles, numbers, anchor,
                                     frame_offset, fps, width, height)
            if not identities.selected:
                preferred = {key: index for index, (_, key) in enumerate(numbered)}
                matches.sort(key=lambda match: (preferred.get(match[1], limit), match[0]))
            matches = sorted(matches[:limit])
            ambiguous = len(matches) < min(len(numbers), limit)
            if matches:
                for number, key, _ in matches:
                    if all(part is None for part in identities.templates[number]) and key in profiles:
                        identities.templates[number] = profiles[key]
                if not identities.selected and not ambiguous:
                    matched_numbers = {n for n, _, _ in matches}
                    identities.templates = {n: p for n, p in identities.templates.items() if n in matched_numbers}
                history = _anchored_frames(history, matches, identities.templates, fps, court)
                locked = {n for n, _, _ in matches
                          if all(part is not None for part in identities.templates[n])}
                numbered = [(n, n) for n, _, _ in matches]
            elif identities.selected:
                numbered = []
            else:
                numbered, _ = _continue_identities(identities, profiles, tracks, [k for _, k in numbered],
                                                    scene_id, limit, numbered)
        elif identities.templates or identities.local_ids:
            chosen = [key for _, key in numbered]
            candidates = profiles
            if (scene_anchor is not None and scene_anchor is not anchor and scene_anchor.ids
                    and scene_anchor.scene_id == scene_id
                    and frame_offset <= scene_anchor.frame_index < frame_offset + len(history)):
                # 新机位只用当前框筛选对打者，不能将画面左右顺序当成全片身份。
                local = TrackingIdentities(scene_anchor)
                matched = _anchor_tracks(tracks, local.templates, profiles, scene_anchor.ids,
                                         scene_anchor, frame_offset, fps, width, height)
                if len(matched) == len(scene_anchor.ids):
                    chosen = [key for _, key, _ in matched]
                    candidates = {k: profiles[k] for k in chosen if k in profiles}
            numbered, ambiguous = _continue_identities(identities, candidates, tracks, chosen,
                                                        scene_id, limit, numbered)
        else:
            for number, key in numbered:
                identities.templates[number] = profiles.get(key, (None, None))
            identities.next_id = max((n for n, _ in numbered), default=0) + 1
        for number, key in numbered:
            if key in tracks and not near:
                if (number in identities.templates and key in locked and (scene_id, number) in identities.positions
                        and any(part is None for part in identities.templates[number])):
                    identities.templates[number] = profiles[key]
                identities.positions[scene_id, number] = tracks[key][-1][2]
        if info is not None:
            info["identity_ambiguous"] = ambiguous
    if info is not None:
        info["locked_players"] = [number for number, key in numbered if key in locked]
    return {number: PoseSequence([frame.get(key) or PoseFrame(i, i / fps, [], width, height)
                                  for i, frame in enumerate(history)],
                                 fps, width, height)
            for number, key in numbered}


def preview_players(video_path, frame_index=None, *, time_sec=None, scene_id=1, frame_span=None,
                    config=None, table=None, backend="mediapipe", court=None, session=None,
                    crop_rect=None, table_polygon=None, net_polygon=None,
                    **pose_options):
    """标注原片锚点上的候选人，并用所在镜头估计球台。"""
    from . import pose, video
    from .court import detect_court
    from .models import normalize_crop_rect

    if time_sec is not None and (frame_index is not None or not isfinite(time_sec) or time_sec < 0):
        raise ValueError("请指定帧号或非负预览时间")
    if frame_index is not None and (type(frame_index) is not int or frame_index < 0):
        raise ValueError("预览帧号须为非负整数")
    config = config or ComputeConfig()
    table_polygon = table_polygon if table_polygon else None
    net_polygon = net_polygon if net_polygon else None
    if frame_index is None and time_sec is None:
        frame_index = frame_span.start_frame if frame_span else 0
    if time_sec is None and frame_span is None and frame_index <= 2 and crop_rect is None:
        with closing(video.read_video(video_path)) as frames:
            row = next(islice(frames, frame_index, None), None)
        if row is None:
            raise ValueError(f"视频没有第 {frame_index} 帧")
        _, seconds, image = row
    else:
        info = video.probe_video(video_path)
        if crop_rect is not None:
            crop_rect = normalize_crop_rect(crop_rect, info.width, info.height)
        if time_sec is not None:
            frame_index = int(time_sec * info.fps + 1e-9)
        if frame_span is not None and frame_index not in frame_span:
            raise ValueError("预览锚点不在所选机位内")
        image = video.read_frame_at(video_path, frame_index=frame_index, crop_rect=crop_rect)
        seconds = frame_index / info.fps
    scope = dict(anchor_frame=frame_index, frame_span=frame_span) if frame_index or frame_span else {}
    if court is None:
        court_kwargs = dict(table=table, court_roi=config.court_roi, **scope)
        if crop_rect is not None:
            court_kwargs["crop_rect"] = crop_rect
        if table_polygon is not None:
            court_kwargs["table_polygon"] = table_polygon
        if net_polygon is not None:
            court_kwargs["net_polygon"] = net_polygon
        court = detect_court(video_path, **court_kwargs)
    timestamp = round(seconds * 1000)
    gpu = (config.mode in ("gpu", "hybrid") and config.pose_device != "cpu"
           and not (session is not None and session.pose_fallback))

    def estimate(name, use_gpu):
        info = {}
        if use_gpu and session is not None:
            info["gpu_status"] = session.status()
            resource = nullcontext(session.estimator(name, config, info, pose_options))
        else:
            if use_gpu:
                info["gpu_status"] = pose.gpu_status()
            resource = closing(pose._estimator(name, use_gpu, config, info, pose_options))
        with resource as estimator:
            detected = estimator.estimate(image, timestamp)
            poses = [detected] if isinstance(detected, PoseFrame) else detected or []
            if any(len(person.landmarks) != 33 for person in poses):
                raise ValueError("姿态后端每人必须返回 33 个关键点")
            return poses

    if gpu:
        try:
            poses = estimate(config.gpu_backend, True)
        except Exception as exc:
            if config.mode == "gpu":
                raise RuntimeError(f"GPU 姿态后端 {config.gpu_backend} 不可用：{exc}") from exc
            if session is not None:
                session.pose_fallback = f"{config.gpu_backend} 不可用，回退 CPU：{exc}"
            poses = estimate(backend, False)
    else:
        poses = estimate(backend, False)

    preview = image.copy()
    draw_court = getattr(video, "draw_court", None)
    if draw_court is not None:
        annotated = draw_court(preview, court)
        if annotated is not None:
            preview = annotated
    height, width = preview.shape[:2]
    anchor = PreviewAnchor(frame_index, scene_id, preview, [], court)
    color = (65, 225, 255)
    candidates = _sorted_candidates(poses, court)
    for number, candidate in enumerate(candidates, 1):
        (x, y), (u, v) = np.rint(candidate.box * [width - 1, height - 1]).astype(int)
        cv2.rectangle(preview, (x, y), (u, v), color, 2)
        cv2.putText(preview, str(number), (x, max(18, y - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    .65, color, 2, cv2.LINE_AA)
        anchor.ids.append(number)
        anchor.boxes[number] = tuple(map(float, (candidate.box * [width, height]).ravel()))
        anchor.centers[number] = tuple(map(float, candidate.center * [width, height]))
        clothing, confident = _clothing(image, candidate.pose)
        if confident and all(part is not None for part in clothing) and not any(
                other is not candidate and _overlap(other.box, candidate.box) > .18 for other in candidates):
            anchor.clothing[number] = PlayerClothingProfile(*clothing, samples=1, locked=True)
        scores = _zone_scores(candidate.center, candidate.box, court)
        if scores.size and scores.max() >= .38:
            side = ("left", "right") if court.orientation == "side" else ("far", "near")
            zone = int(np.argmax(scores))
            if zone < len(side):
                anchor.positions[number] = side[zone]
    return anchor
