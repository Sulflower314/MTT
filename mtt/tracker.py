"""多人关联。内部轨迹号只用于跟踪，输出时按初始稳定位置编号。"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .models import PoseFrame, PoseSequence


def parse_players(value):
    if value == "all":
        return None
    parts = str(value).split(",")
    if any(not x.strip().isdecimal() or int(x) < 1 for x in parts):
        raise ValueError("球员编号应为 all 或以逗号分隔的正整数")
    return sorted(set(map(int, parts)))


def _geometry(pose):
    torso = [pose.point(name) for name in
             ("left_shoulder", "right_shoulder", "left_hip", "right_hip")]
    points = [(p.x, p.y) for p in torso if p]
    if len(points) < 3:
        return None
    center = np.mean(points, axis=0)
    if not (.035 < center[0] < .965 and .05 < center[1] < .95):
        return None
    visible = np.array([(p.x, p.y) for p in pose.landmarks
                        if p.visibility >= .5 and 0 <= p.x <= 1 and 0 <= p.y <= 1])
    if len(visible) < 3 or np.ptp(visible[:, 1]) < .14 or np.ptp(points, axis=0)[1] < .055:
        return None
    box = np.array([visible.min(axis=0), visible.max(axis=0)])
    return center, box, np.array(points)


def _appearance(image, torso, pose, face_hook):
    if image is None:
        return None
    h, w = image.shape[:2]
    inset = .25 * np.ptp(torso, axis=0)
    (x, y), (u, v) = (np.clip([torso.min(0)+inset, torso.max(0)-inset], 0, 1) * [w, h]).astype(int)
    if x >= u or y >= v:
        return None
    hsv = cv2.cvtColor(image[y:v, x:u], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, None).ravel(), face_hook(image, pose) if face_hook else None


def _difference(a, b):
    if a is None or b is None:
        return 0
    diff = 1 - float(a[0] @ b[0])
    if a[1] is not None and b[1] is not None:
        diff = .6 * diff + .4 * min(1, np.linalg.norm(np.subtract(a[1], b[1])))
    return diff


def _iou(a, b):
    area = np.prod(np.maximum(0, np.minimum(a[1], b[1]) - np.maximum(a[0], b[0])))
    return area / max(1e-8, np.prod(a[1]-a[0]) + np.prod(b[1]-b[0]) - area)


@dataclass
class _Track:
    center: np.ndarray
    box: np.ndarray
    velocity: np.ndarray
    last: int
    appearance: tuple | None


class PlayerTracker:
    def __init__(self, fps=30, enable_reid=False, face_hook=None):
        self.fps = fps
        self.enable_reid = enable_reid
        self.face_hook = face_hook
        self.active = {}
        self.next_id = 1

    def update(self, index, poses, image=None):
        candidates = []
        for pose in poses:
            geometry = _geometry(pose)
            if geometry is None:
                continue
            center, box, torso = geometry
            feature = _appearance(image, torso, pose, self.face_hook) if self.enable_reid else None
            candidates.append((center, box, feature, pose))
        candidates.sort(key=lambda c: c[0][0])
        self.active = {k: t for k, t in self.active.items()
                       if index - t.last <= max(3, round(.5 * self.fps))}
        ids = list(self.active)
        costs = np.full((len(ids), len(candidates)), 1e4)
        for i, track in enumerate(self.active.values()):
            gap = index - track.last
            shift = track.velocity * gap
            height = track.box[1, 1] - track.box[0, 1]
            radius = min(.25, max(.045, .18 * height) * (30 / self.fps)**.5 + .035 * (gap-1))
            for j, (center, box, _, _) in enumerate(candidates):
                distance = np.linalg.norm(center - track.center - shift)
                ratio = (box[1, 1] - box[0, 1]) / height
                if distance <= radius and .5 < ratio < 2:
                    costs[i, j] = distance / radius + .35 * (1 - _iou(track.box + shift, box))
        viable = costs < 2
        for i, j in zip(*np.where(viable)):
            track = self.active[ids[i]]
            if index - track.last > 1 or viable[i].sum() > 1 or viable[:, j].sum() > 1:
                costs[i, j] += .95 * _difference(track.appearance, candidates[j][2])
        # 两人重叠且只检出一人，代价相近时保留空帧，等待下一帧分离。
        ambiguous = set()
        for j in range(len(candidates)):
            possible = np.flatnonzero(viable[:, j])
            if len(possible) >= 2 and viable[possible].any(axis=0).sum() == 1:
                best, second = sorted(costs[possible, j])[:2]
                if second - best < .08:
                    ambiguous.add(j)
        matches = {j: ids[i] for i, j in zip(*linear_sum_assignment(costs)) if viable[i, j]}
        result = {}
        for j, (center, box, appearance, pose) in enumerate(candidates):
            if j in ambiguous:
                continue
            key = matches.get(j)
            if key is None:
                key = self.next_id
                self.next_id += 1
                velocity = np.zeros(2)
            else:
                old = self.active[key]
                velocity = .7 * (center - old.center) / (index - old.last) + .3 * old.velocity
                if viable[:, j].sum() > 1 and old.appearance is not None:
                    appearance = old.appearance
            self.active[key] = _Track(center, box, velocity, index, appearance)
            result[key] = pose
        return result


def stable_sequences(history, fps, width, height):
    """短暂闪现不占用球员号，缺测位置不复制历史姿态。"""
    tracks = {}
    for frame in history:
        for key, pose in frame.items():
            tracks.setdefault(key, []).append(pose)
    minimum = min(len(history), max(3, round(fps * .12)))
    stable = [k for k, poses in tracks.items() if len(poses) >= minimum]

    def position(key):
        poses = tracks[key][:max(3, round(fps * .3))]
        return float(np.median([_geometry(p)[0][0] for p in poses]))

    sequences = {}
    for number, key in enumerate(sorted(stable, key=position), 1):
        frames = [frame.get(key) or PoseFrame(i, i/fps, [], width, height)
                  for i, frame in enumerate(history)]
        sequences[number] = PoseSequence(frames, fps, width, height)
    return sequences
