"""球员身份关联、主对打者筛选和首帧选人预览。"""

from contextlib import closing
from dataclasses import dataclass, field
from itertools import combinations, islice

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .models import ComputeConfig, PlayerClothingProfile, PoseFrame, PoseSequence


_TORSO = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
_KNEES = ("left_knee", "right_knee")
_RECONNECT_SECONDS = 1.8
_LOCK_SAMPLES = 3
_INVALID_COST = 1e4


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

    __slots__ = ("locked_ids",)

    def __init__(self):
        super().__init__()
        self.locked_ids = ()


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

    def _motion_cost(self, track, candidate, predicted, index):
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
            if difference > (.68 if continuous else .43) or (candidate.covered and difference > .32):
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

        self.active = {key: t for key, t in self.active.items()
                       if index - t.last <= (self.reconnect_gap if t.profile.locked else self.short_gap)}
        ids = list(self.active)
        horizon = max(1, round(.35 * self.fps))
        predictions = [t.predict(index, horizon) for t in self.active.values()]
        recent_boxes = {key: t.box + (predicted - t.center)
                        for (key, t), predicted in zip(self.active.items(), predictions)
                        if index - t.last <= 2}
        costs = np.full((len(ids), len(candidates)), _INVALID_COST)
        for row, (track, predicted) in enumerate(zip(self.active.values(), predictions)):
            for col, candidate in enumerate(candidates):
                costs[row, col] = self._motion_cost(track, candidate, predicted, index)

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
        for col, candidate in enumerate(candidates):
            if col in ambiguous:
                continue
            key = matches.get(col)
            if key is None:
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
            if candidate.confident and not candidate.covered and competing_rows[col] <= 1:
                # 近期漏检的人仍可能遮挡当前样本，检查其预测框。
                covered = any(other_key != key and _overlap(candidate.box, box) > .18
                              for other_key, box in recent_boxes.items())
                if not covered:
                    track.learn_clothing(candidate.clothing)
            result[key] = candidate.pose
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


def stable_sequences(history, fps, width, height, *, court=None, max_players=None,
                     preview_ids=(), info=None):
    """选出主对打者，保留选人编号并按帧对齐实测姿态。"""
    tracks, locked = {}, set()
    for index, frame in enumerate(history):
        locked.update(getattr(frame, "locked_ids", ()))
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

    if info is not None:
        info["locked_players"] = [number for number, key in numbered if key in locked]
    return {number: PoseSequence([frame.get(key) or PoseFrame(i, i / fps, [], width, height)
                                  for i, frame in enumerate(history)],
                                 fps, width, height)
            for number, key in numbered}


def preview_players(video_path, frame_index=0, *, config=None, table=None, backend="mediapipe"):
    """标注指定帧上的候选人，首帧编号可直接用于 ComputeConfig.preview_ids。"""
    from . import pose, video
    from .court import detect_court

    if type(frame_index) is not int or frame_index < 0:
        raise ValueError("预览帧号须为非负整数")
    config = config or ComputeConfig()
    with closing(video.read_video(video_path)) as frames:
        row = next(islice(frames, frame_index, None), None)
    if row is None:
        raise ValueError(f"视频没有第 {frame_index} 帧")
    _, seconds, image = row
    court = detect_court(video_path, table=table, court_roi=config.court_roi)
    timestamp = round(seconds * 1000)
    gpu = config.mode in ("gpu", "hybrid") and config.pose_device != "cpu"

    def estimate(name, use_gpu):
        info = {"gpu_status": pose.gpu_status()} if use_gpu else {}
        with closing(pose._estimator(name, use_gpu, config, info, {})) as estimator:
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
    numbers = []
    color = (65, 225, 255)
    for number, candidate in enumerate(_sorted_candidates(poses, court), 1):
        (x, y), (u, v) = np.rint(candidate.box * [width - 1, height - 1]).astype(int)
        cv2.rectangle(preview, (x, y), (u, v), color, 2)
        cv2.putText(preview, str(number), (x, max(18, y - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    .65, color, 2, cv2.LINE_AA)
        numbers.append(number)
    return preview, numbers, court
