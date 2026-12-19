"""从同一机位的局部背景估计球台、站位和球路搜索范围。"""

from dataclasses import dataclass
import math
from os import PathLike
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .models import CourtGeometry, FrameSpan, Rect
from .video import _capture, _read_frames, _video_info

if TYPE_CHECKING:
    from .ball import TableConfig


_UNIT_TABLE = np.float32(((0, 0), (1, 0), (1, 1), (0, 1)))


def _polygon_area(points):
    points = np.asarray(points, dtype=np.float32)
    return abs(float(cv2.contourArea(points))) if len(points) >= 3 else 0.0


def validate_polygon(points, name="多边形"):
    """Validate the ordered four-corner polygon used by manual calibration."""
    if points is None:
        return None
    if len(points) != 4:
        raise ValueError(f"{name}必须包含有序四个点")
    result = tuple((float(point[0]), float(point[1])) for point in points)
    if not all(math.isfinite(value) for point in result for value in point):
        raise ValueError(f"{name}坐标必须为有限数")
    if _polygon_area(result) < 1e-3:
        raise ValueError(f"{name}四点不能共线或退化")
    # 相邻边不能穿过对角线，否则会形成蝴蝶结。
    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    def intersects(a, b, c, d):
        return (cross(a, b, c) * cross(a, b, d) < 0 and
                cross(c, d, a) * cross(c, d, b) < 0)
    if intersects(result[0], result[1], result[2], result[3]) or \
            intersects(result[1], result[2], result[3], result[0]):
        raise ValueError(f"{name}四点不能形成自交蝴蝶结")
    return result


def fuse_polygons(polygons):
    """逐顶点中位数融合同一机位的有序四点标定。"""
    valid = [validate_polygon(poly) for poly in polygons if poly and len(poly) == 4]
    if not valid:
        return ()
    return tuple(tuple(float(value) for value in np.median(np.asarray(valid)[:, index], axis=0))
                 for index in range(4))


def order_table_polygon(points):
    """将四个台面角点整理为顺时针（左上→右上→右下→左下）。"""
    array = np.asarray(points, dtype=np.float32)
    if array.shape != (4, 2):
        return tuple(tuple(map(float, point)) for point in array)
    hull = cv2.convexHull(array, clockwise=False).reshape(-1, 2)
    if len(hull) == 4 and cv2.contourArea(hull) >= 1e-3:
        ordered = np.roll(hull, -int(np.argmin(hull.sum(axis=1))), axis=0)
        return tuple((float(point[0]), float(point[1])) for point in ordered)
    return tuple((float(point[0]), float(point[1])) for point in array)


def _net_polygon_from_posts(posts, table_y, *, width=None, height=None):
    """根据两根网柱顶点与台面高度生成有序 4 点球网多边形 [top_left, top_right, bot_right, bot_left]。"""
    posts = np.asarray(posts, dtype=np.float32)
    if posts.shape != (2, 2) or not np.all(np.isfinite(posts)):
        return ()
    ty = float(table_y)
    if not math.isfinite(ty):
        ty = float(posts[:, 1].max()) + 8.0
    w = float(width) if width is not None and float(width) > 0 else None
    h = float(height) if height is not None and float(height) > 0 else None
    if posts[0, 0] < posts[1, 0] or (posts[0, 0] == posts[1, 0] and posts[0, 1] <= posts[1, 1]):
        p0, p1 = posts[0], posts[1]
    else:
        p0, p1 = posts[1], posts[0]
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    if w is not None:
        x0 = float(np.clip(x0, 0.0, w))
        x1 = float(np.clip(x1, 0.0, w))
    dx = x1 - x0
    if dx >= 4.0:
        lift = max(4.0, ty - 0.5 * (y0 + y1))
        bot0 = ty if y0 < ty - 1.0 else y0 + lift
        bot1 = ty if y1 < ty - 1.0 else y1 + lift
        if h is not None:
            bot0 = min(h, max(bot0, min(4.0, h)))
            y0 = max(0.0, min(y0, bot0 - min(2.0, bot0)))
            bot1 = min(h, max(bot1, min(4.0, h)))
            y1 = max(0.0, min(y1, bot1 - min(2.0, bot1)))
        return ((x0, y0), (x1, y1), (x1, bot1), (x0, bot0))
    cx = 0.5 * (x0 + x1)
    half_w = max(4.0, min(8.0, 0.008 * w)) if w is not None else 4.0
    if w is not None:
        half_w = min(half_w, max(1.0, 0.25 * w))
        x0 = max(0.0, min(w - 2.0 * half_w, cx - half_w))
        x1 = min(w, x0 + 2.0 * half_w)
    else:
        x0, x1 = cx - half_w, cx + half_w
    top_y = min(y0, y1)
    bot_y = max(ty, max(y0, y1), top_y + 8.0)
    if h is not None:
        bot_y = min(h, max(bot_y, min(4.0, h)))
        top_y = max(0.0, min(top_y, bot_y - min(4.0, bot_y)))
    return ((x0, top_y), (x1, top_y), (x1, bot_y), (x0, bot_y))


def _geometry_kwargs(net_polygon):
    """Build optional CourtGeometry fields while keeping old model versions usable."""
    try:
        from dataclasses import fields
        from .models import CourtGeometry
        names = {field.name for field in fields(CourtGeometry)}
    except (ImportError, TypeError):
        names = set()
    return {"net_polygon": list(net_polygon)} if "net_polygon" in names else {}


@dataclass
class _Surface:
    quad: np.ndarray
    score: float
    rails: float
    clipped: bool


def _background(path, anchor_frame, frame_span, crop_rect=None):
    width = height = 0
    samples = []
    try:
        with _capture(path) as cap:
            info = _video_info(cap)
            source_width, source_height = info.width, info.height
            width, height = source_width, source_height
            if crop_rect is not None:
                try:
                    from .models import normalize_crop_rect
                    normalized = normalize_crop_rect(crop_rect, source_width, source_height)
                except ImportError:
                    normalized = crop_rect
                if normalized is not None:
                    cx1, cy1, cx2, cy2 = normalized
                    width, height = cx2 - cx1, cy2 - cy1
            start = frame_span.start_frame if frame_span is not None else 0
            stop = min(frame_span.end_frame, info.frame_count) if frame_span is not None else info.frame_count
            if start >= stop:
                return None, width, height
            radius = math.floor(info.fps)
            if anchor_frame is None:
                # 无锚点时沿用从片头（或选区起点）观察约两秒的行为。
                anchor_frame = min(start + radius, stop - 1)
            elif type(anchor_frame) is not int or not 0 <= anchor_frame < info.frame_count:
                raise ValueError("球台检测锚点帧超出视频范围")
            low = max(start, anchor_frame - radius)
            high = min(stop, anchor_frame + radius + 1)
            if low >= high:
                return None, width, height
            indices = np.linspace(low, high - 1, min(11, high - low)).round().astype(int)
            for _, _, frame in _read_frames(cap, path, info.fps, indices):
                if frame.ndim != 3 or frame.shape[2] != 3:
                    continue
                if crop_rect is not None and normalized is not None:
                    frame = np.ascontiguousarray(frame[cy1:cy2, cx1:cx2])
                if samples and frame.shape[:2] != (height, width):
                    break
                height, width = frame.shape[:2]
                scale = min(1, 960 / max(width, height))
                if scale < 1:
                    size = max(1, round(width * scale)), max(1, round(height * scale))
                    frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                samples.append(frame)
    except (RuntimeError, cv2.error):
        pass
    return (np.median(samples, axis=0).astype(np.uint8) if samples else None), width, height


def _bounds(points):
    return np.r_[points.min(axis=0), points.max(axis=0)]


def _rectangle(box):
    x1, y1, x2, y2 = box
    return np.float32(((x1, y1), (x2, y1), (x2, y2), (x1, y2)))


def _white_lines(hsv):
    height, width = hsv.shape[:2]
    white = cv2.inRange(hsv, (0, 0, 146), (179, 72, 255))
    edges = cv2.Canny(white, 50, 120)
    segments = cv2.HoughLinesP(edges, 1, np.pi / 180, max(12, round(width * .023)),
                               minLineLength=max(9, round(width * .025)),
                               maxLineGap=max(4, round(width * .014)))
    if segments is None:
        return np.empty((0, 2, 2), dtype=np.float32)
    return segments.reshape(-1, 2, 2).astype(np.float32)


def _matching_line(lines, start, end, tolerance):
    """匹配同向且覆盖目标线段的霍夫线，限制偏移及端点外溢。"""
    length = np.linalg.norm(end - start)
    if length < 3 or not len(lines):
        return 0., None
    direction = (end - start) / length
    normal = np.array((-direction[1], direction[0]))
    along = (lines - start) @ direction
    across = (lines - start) @ normal
    low = along.min(axis=1)
    high = along.max(axis=1)
    overlap = np.maximum(0, np.minimum(high, length) - np.maximum(low, 0))
    overflow = np.maximum(0, -low) + np.maximum(0, high - length)
    distance = np.abs(across).max(axis=1)
    angle = np.abs(across[:, 1] - across[:, 0]) / np.maximum(1, high - low)
    quality = overlap / length * np.clip(1 - .45 * distance / tolerance, 0, 1)
    quality *= np.clip(1 - overflow / length, 0, 1)
    quality[(distance > tolerance) | (angle > .24) | (overlap < .28 * length)] = 0
    best = int(np.argmax(quality))
    return float(quality[best]), lines[best] if quality[best] > 0 else None


def _quadrilateral(contour):
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    quad = cv2.approxPolyDP(hull, .012 * perimeter, True).reshape(-1, 2).astype(np.float32)
    while len(quad) > 4:
        left, right = np.roll(quad, 1, axis=0) - quad, np.roll(quad, -1, axis=0) - quad
        lost_area = np.abs(left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0])
        quad = np.delete(quad, np.argmin(lost_area), axis=0)
    if len(quad) != 4 or cv2.contourArea(quad) < .74 * cv2.contourArea(hull):
        return None
    return quad


def _surfaces(hsv, lines):
    height, width = hsv.shape[:2]
    size = max(3, round(min(width, height) / 39) | 1)
    close = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    narrow_close = np.ones((max(3, size//2), max(3, 2*size//3)), np.uint8)
    opening = np.ones((3, 3), dtype=np.uint8)
    candidates = []
    masks = (((34, 45, 36), (92, 255, 250)), ((85, 55, 34), (137, 255, 255)),
             ((117, 28, 42), (153, 155, 255)), ((0, 0, 29), (179, 58, 143)),
             ((80, 8, 70), (125, 70, 155)), ((85, 160, 34), (137, 255, 255)))
    for index, (low, high) in enumerate(masks):
        saturated_blue = index == len(masks) - 1
        mask = cv2.inRange(hsv, low, high)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, opening)
        # 蓝色窄台面用较小的闭运算，减少与网带、支架或衣服粘连。
        kernel = narrow_close if index == 4 or saturated_blue else close
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour) / (width * height)
            if not .004 <= area <= .27:
                continue
            quad = _quadrilateral(contour)
            if quad is None:
                continue
            x1, y1, x2, y2 = _bounds(quad)
            span, depth = x2 - x1, y2 - y1
            if span < .13 * width or depth < .018 * height or depth > .52 * height:
                continue
            borders = (x1 <= 1, y1 <= 1, x2 >= width - 2, y2 >= height - 2)
            if sum(map(int, borders)) > 1 or y2 < .23 * height or y1 > .89 * height:
                continue
            if saturated_blue and span > .86 * width and any(borders):
                continue
            fill = area * width * height / cv2.contourArea(quad)
            if fill < .69:
                continue
            rails = []
            tolerance = max(3, min(.025 * span, .18 * depth))
            for start, end in zip(quad, np.roll(quad, -1, axis=0)):
                rails.append(_matching_line(lines, start, end, tolerance)[0])
            rail_score = sum(sorted(rails)[-3:]) / 3
            supported_edges = sum(rail > .23 for rail in rails)
            # 同色相时用饱和度分离台面，至少两条白边共同支持轮廓。
            if saturated_blue and (supported_edges < 2 or max(rails) < .50):
                continue
            if span > .86 * width and supported_edges < 2:
                continue
            if index == 4 and (any(borders) or span < .19 * width or span < 3 * depth):
                continue
            if index == 3 and rail_score < .11:
                if any(borders) or fill < .83 or area < .02 or y1 < .30 * height:
                    continue
            cx, cy = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
            centrality = 1 - min(1, 1.5 * abs(cx - .5) + 1.4 * abs(cy - .64))
            # 围挡常横贯画面且边缘缺少与台面两侧一致的白线。
            score = (.26 * min(1, area / .075) + .17 * centrality + .13 * min(fill, 1)
                     + .27 * rail_score + .08 * min(1, span / (.46 * width)))
            if index == 4:
                score += .14 * centrality
            if borders[-1] and depth > span and not supported_edges:
                continue
            candidates.append(_Surface(quad, score, rail_score, any(borders)))
    return sorted(candidates, key=lambda candidate: candidate.score, reverse=True)[:14]


def _net(quad, lines):
    transform = cv2.getPerspectiveTransform(_UNIT_TABLE, quad)
    middle = np.float32([[(.5, 0), (.5, 1), (.5, .5)]])
    first, second, center = cv2.perspectiveTransform(middle, transform)[0]
    # 网高约为台宽的十分之一。斜侧视时网宽严重缩短，改用台长补足比例。
    ends = (quad[[0, 1]] + quad[[3, 2]]) / 2
    span = np.linalg.norm(ends[1] - ends[0])
    net_width = np.linalg.norm(second - first)
    lift = max(2., .10 * abs(second[0] - first[0]), .055 * span)
    base = np.array((first, second))
    posts = base - (0, lift)
    tolerance = max(3., .50 * lift)
    # 搜索不同投影高度。接近竖直的网线还需延伸到台面上方。
    top_axis = posts[1] - posts[0]
    vertical = abs(top_axis[0]) < .42 * net_width
    quality = 0.
    for ratio in (.65, 1., 1.45):
        predicted = base - (0, lift * ratio)
        match, line = _matching_line(lines, *predicted, tolerance)
        if line is None:
            continue
        if vertical and line[:, 1].min() > base[:, 1].min() - .30 * lift:
            continue
        if match > quality:
            quality = match
            if vertical:
                posts = predicted
            else:
                vector = line[1] - line[0]
                y = line[0, 1] + (base[:, 0] - line[0, 0]) * vector[1] / vector[0]
                posts = np.column_stack((base[:, 0], np.minimum(y, base[:, 1] - 1)))
    return center, posts, quality


def _axes(quad, lines, net_x=None):
    """把角点排成 (远端或左端、另一端、另一端、起始端) 的环。"""
    # 台边与网带平行时，先排除紧贴轮廓的白边。
    for start, end in zip(quad, np.roll(quad, -1, axis=0)):
        vector = end - start
        length = max(1., np.linalg.norm(vector))
        direction = vector / length
        along = (lines - start) @ direction
        across = (lines - start) @ (-direction[1], direction[0])
        overlap = np.minimum(along.max(axis=1), length) - np.maximum(along.min(axis=1), 0)
        rail = (np.abs(across).max(axis=1) <= max(3., .023 * length)) & (overlap > .55 * np.ptp(along, axis=1))
        lines = lines[~rail]
    hypotheses = []
    for offset in (0, 1):
        ordered = np.roll(quad, -offset, axis=0)
        ends = (ordered[[0, 1]] + ordered[[3, 2]]) / 2
        dx, dy = np.abs(ends[1] - ends[0])
        side = dx >= 1.10 * dy
        center, posts, net_score = _net(ordered, lines)
        widths = np.linalg.norm(ordered[[3, 2]] - ordered[[0, 1]], axis=1)
        taper = min(widths) / max(1., max(widths))
        projected_ratio = math.hypot(dx, dy) / max(1., widths.mean())
        if side:
            prior = .32 * min(1., projected_ratio / 2.3)
        else:
            prior = .10 + .42 * (1 - taper) + .08 * min(1., projected_ratio)
        score = prior + .54 * net_score
        if net_x is not None:
            score += .08 * max(0., 1 - abs(center[0] - net_x) / max(8., dx))
        if ends[0, 0 if side else 1] > ends[1, 0 if side else 1]:
            ordered = ordered[[1, 0, 3, 2]]
        hypotheses.append((score, ordered, "side" if side else "end", center, posts, net_score))
    return max(hypotheses, key=lambda hypothesis: hypothesis[0])


def _overlap(a, b):
    size = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    return float(np.prod(size))


def _player_zones(quad, orientation, width, height):
    x1, y1, x2, y2 = _bounds(quad)
    span = x2 - x1
    if orientation == "side":
        reach = max(.20 * width, .62 * span)
        inside = min(.15 * span, .09 * width)
        left_y = float(quad[[0, 3], 1].mean())
        right_y = float(quad[[1, 2], 1].mean())
        return ((x1 - reach, left_y - .39 * height, x1 + inside, left_y + .27 * height),
                (x2 - inside, right_y - .39 * height, x2 + reach, right_y + .27 * height))
    far, near = (quad[[0, 1]] + quad[[3, 2]]) / 2
    far_width, near_width = np.linalg.norm(quad[[3, 2]] - quad[[0, 1]], axis=1)
    far_reach = max(.10 * width, .77 * far_width)
    near_reach = max(.14 * width, .88 * near_width)
    depth = y2 - y1
    return ((far[0] - far_reach, far[1] - .36 * height,
             far[0] + far_reach, far[1] + .14 * depth),
            (near[0] - near_reach, near[1] - .30 * depth,
             near[0] + near_reach, near[1] + .29 * height))


def _ball_envelope(box, orientation, width, height, net_top, neighbors, confidence):
    x1, y1, x2, y2 = box
    span, depth = x2 - x1, y2 - y1
    retreat = max(.075 * width, (.60 if orientation == "side" else .22) * span)
    lob = max(.24 * height, min(.42 * height, .44 * span))
    below = (.065 if orientation == "side" else .115) * height + .16 * depth
    if confidence < .5:
        retreat = max(retreat, .20 * width)
        lob = max(lob, .39 * height)
        below = max(below, .17 * height)
    limits = np.array((x1 - retreat, min(y1, net_top) - lob, x2 + retreat, y2 + below))
    limits[1] = max(limits[1], min(y1, .045 * height))
    limits[3] = min(limits[3], max(y2, .95 * height))
    # 只有与主台可沿某轴完全分开的邻台才能被矩形包络排除。
    for other in neighbors:
        shifts = np.r_[box[:2] - other[2:], other[:2] - box[2:]]
        axis = int(np.argmax(shifts / (width, height, width, height)))
        if shifts[axis] <= 0 or not _overlap(limits, other):
            continue
        neighbor_edge = other[(axis + 2) % 4]
        middle = (box[axis] + neighbor_edge) / 2
        limits[axis] = max(limits[axis], middle) if axis < 2 else min(limits[axis], middle)
    return limits


def _configuration(table, roi, width, height):
    names = ("net_x", "net_top_y", "table_y", "length_px")
    manual = {} if table is None else {name: getattr(table, name) for name in names
                                       if getattr(table, name) is not None}
    if any(not math.isfinite(value) for value in manual.values()):
        raise ValueError("球台校正值必须为有限像素坐标")
    if (not 0 < manual.get("net_x", 1) < (width or math.inf)
            or not 0 < manual.get("length_px", 1) <= (width or math.inf)
            or not 0 < manual.get("table_y", 1) <= (height or math.inf)
            or not 0 <= manual.get("net_top_y", 0) < manual.get("table_y", height or math.inf)):
        raise ValueError("请检查球台长度、网柱横坐标、网顶与台面像素位置")
    if roi is not None:
        x1, y1, x2, y2 = roi
        if not (0 <= x1 < x2 < math.inf and 0 <= y1 < y2 < math.inf):
            raise ValueError("球台区域须按左上、右下填写有效像素坐标")
        if (width and x1 >= width) or (height and y1 >= height):
            raise ValueError("球台区域须与视频画面相交")
        roi = np.minimum(roi, (width or math.inf, height or math.inf) * 2)
    return manual, roi


def detect_court(video_path: str | PathLike, table: "TableConfig | None" = None,
                 court_roi: Rect | None = None, *, anchor_frame: int | None = None,
                 frame_span: FrameSpan | None = None, crop_rect=None,
                 table_polygon=None, net_polygon=None) -> CourtGeometry:
    """返回原图像素布局。ROI 指定可见台面边界，标量校正单独覆盖网和台高。"""
    background, width, height = _background(video_path, anchor_frame, frame_span, crop_rect)
    if crop_rect is not None:
        try:
            from .models import normalize_crop_rect
            with _capture(video_path) as capture:
                source_info = _video_info(capture)
            normalized_crop = normalize_crop_rect(crop_rect, source_info.width, source_info.height)
        except ImportError:
            normalized_crop = crop_rect
        if normalized_crop is not None:
            cx1, cy1, cx2, cy2 = normalized_crop
            # _background reports the cropped dimensions. Manual points arrive
            # in original-frame coordinates and are translated to the local canvas.
            def local_points(points):
                if points is None:
                    return None
                return [(float(x) - cx1, float(y) - cy1) for x, y in points]
            table_polygon = local_points(table_polygon)
            net_polygon = local_points(net_polygon)
            if court_roi is not None:
                x1, y1, x2, y2 = court_roi
                court_roi = (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1)
            if table is not None:
                from dataclasses import replace as _replace_dc
                updates = {}
                if getattr(table, "net_x", None) is not None:
                    updates["net_x"] = float(table.net_x) - cx1
                if getattr(table, "net_top_y", None) is not None:
                    updates["net_top_y"] = float(table.net_top_y) - cy1
                if getattr(table, "table_y", None) is not None:
                    updates["table_y"] = float(table.table_y) - cy1
                if updates:
                    table = _replace_dc(table, **updates)
    table_polygon = validate_polygon(table_polygon, "球台") if table_polygon is not None else None
    net_polygon = validate_polygon(net_polygon, "球网") if net_polygon is not None else None
    manual, roi = _configuration(table, court_roi, width, height)
    if not width or not height:
        return CourtGeometry(width, height)

    lines = np.empty((0, 2, 2), dtype=np.float32)
    surfaces = []
    if background is not None and min(background.shape[:2]) >= 12:
        hsv = cv2.cvtColor(background, cv2.COLOR_BGR2HSV)
        lines = _white_lines(hsv)
        surfaces = _surfaces(hsv, lines)
        scale = np.float32((width / hsv.shape[1], height / hsv.shape[0]))
        lines *= scale
        for surface in surfaces:
            surface.quad *= scale

    chosen = None
    best_score = 0.
    manual_quad = np.asarray(table_polygon, dtype=np.float32) if table_polygon is not None else None
    if manual_quad is not None:
        # Explicit four-point calibration takes precedence over image detection.
        quad = manual_quad.copy()
        orientation = "side" if np.linalg.norm(quad[1] - quad[0]) >= \
            np.linalg.norm(quad[3] - quad[0]) else "end"
        net_quad = quad if orientation == "side" else np.roll(quad, -1, axis=0)
        net_base, posts, _ = _net(net_quad, lines[:0])
        confidence = .95
        source = "manual"
    else:
        quad = None
    for candidate in surfaces:
        if manual_quad is not None:
            break
        bounds = _bounds(candidate.quad)
        preference = 0.
        if roi is not None:
            intersection = _overlap(bounds, roi)
            union = np.prod(bounds[2:] - bounds[:2]) + np.prod(roi[2:] - roi[:2]) - intersection
            preference = intersection / union
            if preference < .30:
                continue
        axes = _axes(candidate.quad, lines, manual.get("net_x"))
        score = candidate.score + .19 * axes[-1] + preference
        if score > best_score:
            chosen, best_score, layout = candidate, score, axes

    if manual_quad is not None:
        pass
    elif chosen is not None:
        _, quad, orientation, net_base, posts, net_score = layout
        confidence = min(.96, .26 + .78 * chosen.score + .14 * net_score)
        if chosen.clipped:
            confidence = min(confidence, .58 if net_score < .25 else .68)
    else:
        quad = _rectangle(roi if roi is not None else (.20 * width, .54 * height, .80 * width, .66 * height))
        _, quad, orientation, net_base, posts, _ = _axes(quad, lines[:0])
        confidence = .18

    source = "auto" if chosen is not None else "fallback"
    if manual_quad is not None:
        source = "manual"
    if manual_quad is not None:
        # Keep the manually supplied four corners exactly as the user ordered them.
        quad = manual_quad.copy()
    elif roi is not None:
        old_box = _bounds(quad)
        scale = (roi[2:] - roi[:2]) / (old_box[2:] - old_box[:2])
        quad = (quad - old_box[:2]) * scale + roi[:2]
        net_base = (net_base - old_box[:2]) * scale + roi[:2]
        posts = (posts - old_box[:2]) * scale + roi[:2]
        confidence = max(.70, confidence)
        source = "manual"
    elif "length_px" in manual:
        axis = 0 if orientation == "side" else 1
        span = np.ptp(quad[:, axis])
        size = (width, height)[axis]
        length = min(manual["length_px"], size)
        center = manual.get("net_x", net_base[0]) if axis == 0 else net_base[1]
        low = float(np.clip(center - length / 2, 0, size - length))
        old_low = quad[:, axis].min()
        quad[:, axis] = (quad[:, axis] - old_low) * length / span + low
        posts[:, axis] = (posts[:, axis] - old_low) * length / span + low
        net_base[axis] = (net_base[axis] - old_low) * length / span + low

    # table_y 与 net_top_y 沿用 TableConfig 的标量语义。
    table_y = manual.get("table_y", float(net_base[1]))
    if "net_top_y" in manual and manual["net_top_y"] >= table_y:
        lift = max(1., net_base[1] - posts[:, 1].mean())
        table_y = min(height, manual["net_top_y"] + lift)
    if table_y != net_base[1] and roi is None:
        offset = float(np.clip(table_y - net_base[1], -quad[:, 1].min(), height - quad[:, 1].max()))
        quad[:, 1] += offset
        posts[:, 1] += offset
    if net_polygon is not None:
        net_array = np.asarray(net_polygon, dtype=np.float32)
        net_base = net_array[:2].mean(axis=0)
        posts = net_array[:2].copy()
        table_y = float(net_array[2:, 1].mean())
        net_top = float(net_array[:2, 1].mean())
        net_x = float(net_base[0])
    else:
        net_x = manual.get("net_x", float(net_base[0]))
        net_top = manual.get("net_top_y", min(float(posts[:, 1].mean()), table_y - 1))
    posts[:, 0] += net_x - net_base[0]
    net_top = float(np.clip(net_top, 0, height))
    posts[:, 1] += net_top - posts[:, 1].mean()
    if manual and (chosen is not None or len(manual) == 4):
        source = "manual"
        if len(manual) == 4:
            confidence = max(confidence, .72)

    box = _bounds(quad)
    neighbors = []
    if chosen is not None or roi is not None:
        original_box = _bounds(chosen.quad) if chosen is not None else box
        for candidate in surfaces:
            if candidate is chosen or candidate.rails < .20 or candidate.score < .31:
                continue
            other = _bounds(candidate.quad)
            if _overlap(original_box, other) == 0:
                neighbors.append(other)
    envelope = _ball_envelope(box, orientation, width, height, net_top, neighbors, confidence)
    zones = _player_zones(quad, orientation, width, height)

    def clip_rect(rect):
        return tuple(map(float, np.clip(rect, 0, (width, height, width, height))))

    def clip_points(points):
        return tuple(tuple(map(float, point)) for point in np.clip(points, 0, (width, height)))

    def is_valid_poly(points):
        try:
            return validate_polygon(points) is not None
        except (ValueError, TypeError):
            return False

    clipped_box = clip_rect(box)
    clipped_quad = clip_points(quad)
    effective_table_polygon = clipped_quad if manual_quad is not None else order_table_polygon(clipped_quad)
    if not is_valid_poly(effective_table_polygon):
        fallback_quad = tuple(tuple(map(float, point)) for point in _rectangle(clipped_box))
        if not is_valid_poly(fallback_quad):
            clipped_box = clip_rect((0.20 * width, 0.54 * height, 0.80 * width, 0.66 * height))
            fallback_quad = tuple(tuple(map(float, point)) for point in _rectangle(clipped_box))
        effective_table_polygon = order_table_polygon(fallback_quad)

    clipped_posts = clip_points(posts)
    if net_polygon is not None:
        effective_net_polygon = clip_points(net_polygon)
    else:
        effective_net_polygon = _net_polygon_from_posts(clipped_posts, table_y, width=width, height=height)
    if not is_valid_poly(effective_net_polygon):
        effective_net_polygon = _net_polygon_from_posts(clipped_posts, table_y, width=width, height=height)
    if not is_valid_poly(effective_net_polygon):
        safe_net_x = float(np.clip(net_x, 0.0, width)) if math.isfinite(net_x) else 0.5 * width
        safe_net_top = float(np.clip(net_top, 0.0, height)) if math.isfinite(net_top) else 0.48 * height
        safe_table_y = float(np.clip(table_y, 0.0, height)) if math.isfinite(table_y) else 0.60 * height
        fallback_posts = ((safe_net_x, safe_net_top), (safe_net_x, safe_net_top))
        effective_net_polygon = _net_polygon_from_posts(fallback_posts, safe_table_y, width=width, height=height)
    return CourtGeometry(width=width, height=height, table_polygon=effective_table_polygon,
                         table_bbox=clipped_box, table_y=float(table_y), net_x=float(net_x),
                         net_top_y=net_top, net_posts=clipped_posts, confidence=float(confidence),
                         orientation=orientation, player_zones=tuple(map(clip_rect, zones)),
                         ball_envelope=clip_rect(envelope), source=source,
                         **_geometry_kwargs(effective_net_polygon))
