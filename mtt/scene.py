"""缩略图画面证据、镜头边界和全局运动估计。"""

import math
from contextlib import closing
from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np

from . import court
from .models import CourtGeometry, FrameSpan
from .video import read_video_range, read_video_spans


def _thumbnail(image, width=854, height=480):
    h, w = image.shape[:2]
    scale = min(1, width / w, height / h)
    if scale == 1:
        return image
    return cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv2.INTER_AREA)


def _court_from_frame(hsv, width, height):
    """用球台模块的台面、网线和站位几何处理单张缩略图。"""
    if min(hsv.shape[:2]) < 12:
        return None
    lines = court._white_lines(hsv)
    candidates = [(surface, court._axes(surface.quad, lines))
                  for surface in court._surfaces(hsv, lines)]
    if not candidates:
        return None
    surface, (_, quad, orientation, center, posts, net_score) = max(
        candidates, key=lambda item: item[0].score + .19 * item[1][-1])
    confidence = min(.96, .26 + .78 * surface.score + .14 * net_score)
    if surface.clipped:
        confidence = min(confidence, .58 if net_score < .25 else .68)
    if confidence < .47:
        return None
    scale = np.float32((width / hsv.shape[1], height / hsv.shape[0]))
    quad, center, posts = quad * scale, center * scale, posts * scale
    box = court._bounds(quad)
    net_top = max(0., min(float(posts[:, 1].mean()), float(center[1]) - 1))
    zones = court._player_zones(quad, orientation, width, height)
    envelope = court._ball_envelope(box, orientation, width, height, net_top, (), confidence)

    def rect(values):
        return tuple(map(float, np.clip(values, 0, (width, height) * 2)))

    def points(values):
        return tuple(tuple(map(float, point)) for point in np.clip(values, 0, (width, height)))

    return CourtGeometry(width, height, points(quad), rect(box), float(center[1]),
                         float(center[0]), net_top, points(posts), float(confidence),
                         orientation, tuple(map(rect, zones)), rect(envelope), "auto"), net_score


@dataclass
class _Observation:
    index: int
    image: np.ndarray

    @cached_property
    def small(self):
        return _thumbnail(self.image, 320, 180)

    @cached_property
    def hsv(self):
        return cv2.cvtColor(self.small, cv2.COLOR_BGR2HSV)

    @cached_property
    def gray(self):
        return cv2.cvtColor(self.small, cv2.COLOR_BGR2GRAY)

    @cached_property
    def chroma(self):
        return cv2.cvtColor(self.small, cv2.COLOR_BGR2YCrCb)[:, :, 1:]

    @cached_property
    def histogram(self):
        hist = cv2.calcHist([self.hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256])
        return hist / hist.sum()

    @cached_property
    def white(self):
        return np.mean((self.hsv[:, :, 2] > 235) & (self.hsv[:, :, 1] < 42)) > .86

    @cached_property
    def dark(self):
        return np.mean(self.hsv[:, :, 2] < 31) > .87

    @cached_property
    def layout(self):
        height, width = self.image.shape[:2]
        return None if self.white or self.dark else _court_from_frame(self.hsv, width, height)


def _camera_transform(previous, current):
    """用分布在画面各处的双向光流估计全局平移、旋转和尺度。"""
    if min(previous.shape) < 16 or cv2.norm(previous, current, cv2.NORM_INF) <= 3:
        return None
    h, w = previous.shape
    corners = []
    for row in range(3):
        for column in range(4):
            x, y = column * w // 4, row * h // 3
            region = previous[y:(row + 1) * h // 3, x:(column + 1) * w // 4]
            cells = cv2.goodFeaturesToTrack(region, 10, .035, 5)
            if cells is not None:
                corners.append(cells + np.float32([x, y]))
    if not corners:
        return None
    start = np.concatenate(corners)
    options = dict(winSize=(19, 19), maxLevel=2)
    end, forward, _ = cv2.calcOpticalFlowPyrLK(previous, current, start, None, **options)
    if end is None:
        return None
    valid = forward.ravel() == 1
    if valid.sum() < 7:
        return None
    start, end = start[valid], end[valid]
    reverse, backward, _ = cv2.calcOpticalFlowPyrLK(current, previous, end, None, **options)
    if reverse is None:
        return None
    valid = (backward.ravel() == 1) & (np.linalg.norm(start - reverse, axis=2).ravel() < 1.4)
    if valid.sum() < 7:
        return None
    start, end = start[valid], end[valid]
    matrix, inliers = cv2.estimateAffinePartial2D(start, end, ransacReprojThreshold=1.5)
    if matrix is None:
        return None
    locations = start[inliers.ravel() == 1, 0]
    occupied = np.unique((locations * (4 / w, 3 / h)).astype(int), axis=0)
    scale = math.hypot(*matrix[:, 0])
    if (len(locations) < max(7, .57 * len(start)) or len(occupied) < 4
            or np.ptp(locations[:, 0]) < .34 * w or np.ptp(locations[:, 1]) < .22 * h
            or not .76 <= scale <= 1.32):
        return None
    return matrix


def _align(image, matrix, shape, destination_shape=None):
    """把在小图估计的变换应用于目标分辨率，并返回重叠掩码。"""
    destination_shape = image.shape[:2] if destination_shape is None else destination_shape
    h, w = destination_shape
    if matrix is None:
        return image, np.ones((h, w), dtype=bool)
    sy, sx = h / shape[0], w / shape[1]
    matrix = matrix * ((1, sx / sy, sx), (sy / sx, 1, sy))
    aligned = cv2.warpAffine(image, matrix, (w, h))
    valid = cv2.warpAffine(np.full((h, w), 255, np.uint8), matrix, (w, h)) == 255
    return aligned, valid


def _table_change(previous, current, matrix):
    if not (previous.layout and current.layout):
        return .50 if bool(previous.layout) != bool(current.layout) else 0.
    before, after = previous.layout[0], current.layout[0]
    w, h = current.gray.shape[::-1]
    before_points = np.float32(before.table_polygon) * (w / before.width, h / before.height)
    after_points = np.float32(after.table_polygon) * (w / after.width, h / after.height)
    if matrix is not None:
        before_points = cv2.transform(before_points[None], matrix)[0]
    displacement = np.linalg.norm((before_points.mean(0) - after_points.mean(0)) / (w, h))
    size_ratio = np.ptp(after_points, axis=0) / np.maximum(1, np.ptp(before_points, axis=0))
    size_change = np.max(np.abs(np.log(np.maximum(.01, size_ratio))))
    return min(1., float(3 * displacement + .65 * size_change + .25 *
                         (before.orientation != after.orientation)))


def _cut_score(previous, current, matrix, *, refine=False):
    if (previous.white and current.white) or (previous.dark and current.dark):
        return 0.
    gray, valid = _align(previous.gray, matrix, current.gray.shape)
    if np.mean(valid) < .62:
        matrix = None
        gray, valid = previous.gray, np.ones_like(current.gray, dtype=bool)
    delta = current.gray[valid].astype(np.int16) - gray[valid]
    raw = np.mean(np.abs(delta) > 29)
    if (previous.dark != current.dark and raw > .28
            or previous.white != current.white and raw > .62):
        return float(.85 + raw)

    gray_change = np.mean(np.abs(delta - np.median(delta)) > 25)
    hist = cv2.compareHist(previous.histogram, current.histogram, cv2.HISTCMP_BHATTACHARYYA)
    chroma, _ = _align(previous.chroma, matrix, current.gray.shape)
    chroma_change = np.mean(np.max(np.abs(current.chroma[valid].astype(np.int16) - chroma[valid]),
                                  axis=1) > 18)
    # 局部球员运动与同一画面的曝光跳动通常达不到整幅变化门限。
    if gray_change < .08 and chroma_change < .14 and raw < .45:
        return 0.
    table = _table_change(previous, current, matrix)
    changed = (gray_change > .54
               or hist > .27 and (gray_change > .30 or chroma_change > .47)
               or table > .44 and (gray_change > .21 or chroma_change > .28)
               or table > .76 and (gray_change > .11 or chroma_change > .18)
               or refine and hist > .45 and chroma_change > .34)
    return float(gray_change + .55 * hist + .42 * chroma_change + .29 * table) if changed else 0.


def _without_flashes(observations, fps):
    first_white = last_white = None
    for item in observations:
        if item.white:
            first_white = first_white or item
            last_white = item
        else:
            if first_white is not None and item.index - first_white.index >= .24 * fps:
                yield first_white
                if last_white is not first_white:
                    yield last_white
            first_white = last_white = None
            yield item
    if first_white is not None and last_white.index + 1 - first_white.index >= .24 * fps:
        yield first_white
        if last_white is not first_white:
            yield last_white


def possible_scene_change(path, span):
    """完整分析只抽查五个位置，明显变化才进入逐镜头扫描。"""
    indices = sorted({span.start_frame + round((len(span) - 1) * i / 4) for i in range(5)})
    samples = [FrameSpan(i, i + 1) for i in indices]
    previous = None
    with closing(read_video_spans(path, samples)) as frames:
        for index, _, image in frames:
            current = _Observation(index, _thumbnail(image, 320, 180))
            if previous is not None and _cut_score(previous, current, None):
                return True
            previous = current
    return False


def _refine_cut(path, before, after, fps, end_frame):
    """只在粗切点邻域逐帧搜索，闪白段由前后的非白帧判定。"""
    stop = min(end_frame, after.index + math.ceil(.24 * fps) + 1)
    span = FrameSpan(before.index, stop)
    best_frame, best_score = None, 0.
    with closing(read_video_range(path, frame_span=span)) as frames:
        observations = (_Observation(index, _thumbnail(image, 320, 180))
                        for index, _, image in frames)
        previous = None
        for item in _without_flashes(observations, fps):
            if item.index > after.index:
                break
            if previous is not None:
                matrix = _camera_transform(previous.gray, item.gray)
                score = _cut_score(previous, item, matrix, refine=True)
                if score > best_score:
                    best_frame, best_score = item.index, score
            previous = item
    return best_frame


def _slow_cadence(path, span, fps):
    """只有运动间规律性地插入重复原片帧，才认为像慢放。"""
    size = min(36, max(12, round(fps)), len(span))
    starts = sorted({span.start_frame + round((len(span) - size) * part)
                     for part in (0., .33, .67, 1.)})
    windows = []
    for start in starts:
        if not windows or start >= windows[-1].end_frame:
            windows.append(FrameSpan(start, start + size))
    repeats, native_steps, previous_index, previous = [], [], -2, None
    for index, _, image in read_video_spans(path, windows):
        gray = cv2.cvtColor(_thumbnail(image, 192, 108), cv2.COLOR_BGR2GRAY)
        if index == previous_index + 1:
            diff = cv2.absdiff(previous, gray)
            if np.count_nonzero(diff > 10) >= 5:
                native_steps.append(index)
            elif diff.mean() <= .35:
                repeats.append(index)
        previous_index, previous = index, gray
    gaps = np.diff(native_steps)
    moving_gaps = gaps[(gaps >= 1) & (gaps <= 6)]
    if len(moving_gaps) < 6:
        return False
    cadence = np.bincount(moving_gaps, minlength=7)
    return max(cadence[2:]) >= .60 * len(moving_gaps) and len(repeats) >= .30 * len(native_steps)
