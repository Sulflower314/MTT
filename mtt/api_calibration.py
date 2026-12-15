"""共享 Chat Completions 请求和单机位视觉标定。"""

import base64
import json
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from urllib.parse import urlsplit

import cv2
import numpy as np
import requests

from . import court as local_court
from .models import (ApiCalibrationResult, ClipConfig, CourtGeometry, FrameSpan,
                     PlayerClothingProfile, PreviewAnchor)
from .rally import _activity, _preview
from .scene import _Observation, _camera_transform, _thumbnail
from .tracker import _clothing_histogram
from .video import draw_court, probe_video, read_frame_at, read_video_spans


class ApiError(RuntimeError):
    """可直接显示给用户的 API 错误。"""


class VisionUnsupported(ApiError):
    """当前模型拒绝图像输入。"""


_NO_VISION = "当前 API 模型不支持图像输入。"
_BAD_RESPONSE = "视觉接口返回的标定 JSON 无效或缺少一致的台网坐标。"
_PLAY_CONFIG = ClipConfig()
_PROMPT = """Inspect the table tennis rally in this single camera shot. Return strict JSON only.
Use {"frames":[...]} with one object per supplied frame and its exact integer frame_index.
Each frame object must contain exactly these fields in addition to frame_index:
- table_bbox: [x1,y1,x2,y2] for the playing surface, or table_polygon: [[x,y],...] with
  four visible surface corners clockwise from the top-left. Supply exactly one table field.
- net_line: [[x1,y1],[x2,y2]] for the tops of the two net posts on the main table.
- camera_view: "side", "end", or "oblique".
- players: at most two objects with slot (integer 1 or 2, stable per person across frames), bbox
  [x1,y1,x2,y2], side ("left", "right", "near", or "far"), handedness
  ("left", "right", or "unknown"), top_color and bottom_color (short color names or
  "unknown"), and is_active_player (boolean). Omit bystanders. Only people playing at the
  main table are active. Return an empty list if no players are visible.
- confidence: a number from 0 to 1, and notes: a short string (possibly empty).
Use the grid for both axes: normalized coordinates from 0 to 1, with the origin at the
top-left, not pixels or percentages. Use frame-specific boxes. If the table or net is
unclear, report low confidence. Do not guess a player's handedness when it is unclear."""


def _endpoint(provider):
    url = provider.base_url
    if not url or not provider.model:
        raise ApiError("未配置 API 地址或模型。")
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        parsed = None
    if (parsed is None or not parsed.hostname or parsed.username is not None or parsed.query or parsed.fragment
            or port == 0 or any(char.isspace() or char in "\\?#" for char in url)):
        raise ApiError("API 地址无效。")
    loopback = parsed.hostname in ("localhost", "127.0.0.1", "::1")
    if parsed.scheme != "https" and not (parsed.scheme == "http" and loopback):
        raise ApiError("远程 API 地址必须使用 HTTPS。")
    path = url.rstrip("/")
    return path if parsed.path.rstrip("/").endswith("/chat/completions") else path + "/chat/completions"


def _has_images(messages):
    return any(isinstance(message.get("content"), list) and any(
        isinstance(part, dict) and part.get("type") == "image_url" for part in message["content"]
    ) for message in messages)


def _rejects_images(body):
    error = body.get("error", body.get("message")) if isinstance(body, dict) else body
    code = error.get("code") if isinstance(error, dict) else error
    if isinstance(code, str) and code.casefold() in (
            "vision_not_supported", "image_not_supported", "unsupported_image", "unsupported_image_input"):
        return True
    message = error.get("message") if isinstance(error, dict) else error
    if not isinstance(message, str):
        return False
    message = message.casefold()
    if any(phrase in message for phrase in ("only supports text", "text-only", "仅支持文本", "只支持文本", "仅支持纯文本")):
        return True
    return (any(word in message for word in ("image", "vision", "multimodal", "图像", "图片", "视觉", "多模态"))
            and any(phrase in message for phrase in ("not support", "doesn't support", "unsupported",
                                                      "不支持", "无法处理", "无法接收")))


def _error_body(response):
    try:
        return response.json()
    except ValueError:
        return getattr(response, "text", "")


def chat_completion(provider, messages) -> str:
    """发送文本或图像消息，并在内容返回给调用者前移除凭据。"""
    messages = list(messages)
    images = _has_images(messages)
    if images and not provider.supports_vision:
        raise VisionUnsupported(_NO_VISION)
    endpoint = _endpoint(provider)
    key = provider.get_key()
    if not key:
        raise ApiError("未配置 API Key。")
    try:
        # requests.post 也是旧教练测试使用的补丁入口。
        response = requests.post(endpoint, headers={"Authorization": "Bearer " + key},
                                 json={"model": provider.model, "messages": messages},
                                 timeout=(3, 20), allow_redirects=False)
        status = getattr(response, "status_code", None)
        if isinstance(status, int) and 300 <= status < 400:
            raise ApiError("API 返回重定向，已取消请求。")
        if images and isinstance(status, int) and status >= 400 and _rejects_images(_error_body(response)):
            raise VisionUnsupported(_NO_VISION)
        response.raise_for_status()
        body = response.json()
        if images and _rejects_images(body):
            raise VisionUnsupported(_NO_VISION)
        content = body["choices"][0]["message"]["content"]
        if isinstance(content, str) and content.strip():
            return content.strip().replace(key, "[已隐藏]")
    except requests.Timeout:
        failure = "API 请求超时。"
    except (requests.RequestException, OSError):
        failure = "API 请求失败。"
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError):
        failure = "API 返回的消息结构无效。"
    else:
        failure = "API 返回的消息为空。"
    raise ApiError(failure)


def _candidate_frames(path, span, anchor_frame):
    info = probe_video(path)
    if span.end_frame > info.frame_count or (anchor_frame is not None and anchor_frame not in span):
        raise ValueError("标定帧超出范围")
    start, end = span.start_frame, span.end_frame - 1
    if anchor_frame is not None:
        radius = max(2, round(1.5 * info.fps))
        start, end = max(start, anchor_frame - radius), min(end, anchor_frame + radius)
    candidates = set(np.linspace(start, end, min(9, end - start + 1), dtype=int).tolist())
    if anchor_frame is not None:
        candidates.add(anchor_frame)
    lead = max(1, round(.16 * info.fps))
    previous = {index: max(span.start_frame, index - lead) for index in candidates}
    spans = [FrameSpan(index, index + 1) for index in sorted(candidates | set(previous.values()))]
    with closing(read_video_spans(path, spans)) as frames:
        observations = {index: _Observation(index, _thumbnail(frame, 640, 360))
                        for index, _, frame in frames}

    ranked = {}
    for index in sorted(candidates):
        current = observations.get(index)
        old = observations.get(previous[index])
        if current is None:
            continue
        preview = _preview(current)
        if preview is None or preview.sharpness < 12:
            continue
        active, motion = False, 0.
        if old is not None and old.index != index and old.image.shape == current.image.shape:
            transform = _camera_transform(old.gray, current.gray)
            activity = _activity(old, current, transform, _PLAY_CONFIG)
            active, motion = activity.sustain, activity.score
        ranked[index] = (active, *preview.quality[:3], motion, preview.sharpness)

    if len(ranked) < 2:
        return (), None
    best_sharpness = max(quality[-1] for quality in ranked.values())
    target = anchor_frame if anchor_frame is not None else (start + end) / 2
    if anchor_frame in ranked and ranked[anchor_frame][-1] >= .25 * best_sharpness:
        reference = anchor_frame
    else:
        reference = max(ranked, key=lambda index: (*ranked[index], -abs(index - target)))
    others = sorted((index for index in ranked if index != reference), key=ranked.get, reverse=True)
    active_count = sum(quality[0] for quality in ranked.values())
    count = 3 if active_count >= 3 or (active_count == 0 and len(ranked) >= 3) else 2
    return tuple(sorted([reference, *others[:count - 1]])), reference


def _jpeg_with_grid(image):
    image = _thumbnail(image, 1024, 1024)
    height, width = image.shape[:2]
    grid = image.copy()
    color = (235, 247, 250)
    for tick in range(11):
        x, y = round(tick * (width - 1) / 10), round(tick * (height - 1) / 10)
        cv2.line(grid, (x, 0), (x, height - 1), color, 1, cv2.LINE_AA)
        cv2.line(grid, (0, y), (width - 1, y), color, 1, cv2.LINE_AA)
    cv2.addWeighted(grid, .26, image, .74, 0, dst=grid)
    scale = min(.48, max(.28, min(height, width) / 800))
    for tick in range(11):
        label = f"{tick / 10:.1f}"
        text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
        x, y = round(tick * (width - 1) / 10), round(tick * (height - 1) / 10)
        x = max(0, min(x + 3, width - text_width - 1))
        y = min(height - 2, max(13, y))
        cv2.putText(grid, label, (x, 12), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        cv2.putText(grid, label, (2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("无法编码标定帧")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def _messages(frames, reference):
    parts = []
    for index, image in frames.items():
        label = f"frame_index: {index}" + (" (preview frame)" if index == reference else "")
        parts.extend(({"type": "text", "text": label},
                      {"type": "image_url", "image_url": {"url": _jpeg_with_grid(image)}}))
    return [{"role": "system", "content": _PROMPT}, {"role": "user", "content": parts}]


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("JSON 键重复")
    return result


def _unit(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("坐标或置信度超出范围")
    return float(value)


def _coordinates(value, count):
    if not isinstance(value, list) or len(value) != count:
        raise ValueError("坐标数量无效")
    return tuple(map(_unit, value))


def _box(value):
    x1, y1, x2, y2 = _coordinates(value, 4)
    if x2 - x1 < .01 or y2 - y1 < .01:
        raise ValueError("矩形退化")
    return np.array((x1, y1, x2, y2))


def _points(value, count):
    if not isinstance(value, list) or len(value) != count:
        raise ValueError("点数无效")
    return np.array([_coordinates(point, 2) for point in value])


def _polygon(points):
    hull = cv2.convexHull(np.float32(points), clockwise=False).reshape(-1, 2)
    if len(hull) != 4 or cv2.contourArea(hull) < .001:
        raise ValueError("台面四角退化")
    # 顺时针排列，从图像坐标的左上角开始。
    return np.roll(hull, -int(np.argmin(hull.sum(axis=1))), axis=0)


@dataclass(frozen=True)
class _Player:
    slot: int
    box: np.ndarray
    side: str
    hand: str
    colors: tuple[str, str]


@dataclass(frozen=True)
class _Reading:
    index: int
    box: np.ndarray
    polygon: np.ndarray | None
    net: np.ndarray
    view: str
    confidence: float
    players: dict[int, _Player]


def _players(items):
    if not isinstance(items, list) or len(items) > 2:
        raise ValueError("球员列表无效")
    players, slots = {}, set()
    fields = {"slot", "bbox", "side", "handedness", "top_color", "bottom_color", "is_active_player"}
    for item in items:
        if not isinstance(item, dict) or item.keys() != fields or type(item["is_active_player"]) is not bool:
            raise ValueError("球员字段无效")
        slot = item["slot"]
        if type(slot) is not int or slot not in (1, 2):
            raise ValueError("球员编号无效")
        if slot in slots:
            raise ValueError("球员编号重复")
        slots.add(slot)
        side, hand = item["side"], item["handedness"]
        colors = (item["top_color"], item["bottom_color"])
        if (side not in ("left", "right", "far", "near") or hand not in ("left", "right", "unknown")
                or any(not isinstance(color, str) or not 0 < len(color.strip()) <= 40 for color in colors)):
            raise ValueError("球员属性无效")
        box = _box(item["bbox"])
        if item["is_active_player"]:
            players[slot] = _Player(slot, box, side, hand, tuple(color.strip().casefold() for color in colors))
    return players


def _reading(row, index):
    required = {"net_line", "camera_view", "players", "confidence", "notes"}
    if not isinstance(row, dict) or row.keys() - {"frame_index"} not in (
            required | {"table_bbox"}, required | {"table_polygon"}):
        raise ValueError("标定字段无效")
    view, confidence = row["camera_view"], _unit(row["confidence"])
    if view not in ("side", "end", "oblique") or not isinstance(row["notes"], str) or confidence < .4:
        raise ValueError("机位无效或置信度不足")
    polygon = _polygon(_points(row["table_polygon"], 4)) if "table_polygon" in row else None
    box = local_court._bounds(polygon) if polygon is not None else _box(row["table_bbox"])
    span = box[2:] - box[:2]
    net = _points(row["net_line"], 2)
    center = net.mean(axis=0)
    x, y = center
    if (np.prod(span) < .001 or np.linalg.norm(net[1] - net[0]) < .01
            or not box[0] - .05 * span[0] <= x <= box[2] + .05 * span[0]
            or not max(0., box[1] - max(.06, .65 * span[1])) <= y < box[3]
            or (net[:, 0] < box[0] - .06).any() or (net[:, 0] > box[2] + .06).any()
            or (net[:, 1] > box[3] + .04).any()):
        raise ValueError("网线与台面不一致")
    return _Reading(index, box, polygon, net, view, confidence, _players(row["players"]))


def _matches(a, b):
    if a.view != b.view:
        return False
    span = np.maximum(a.box[2:] - a.box[:2], b.box[2:] - b.box[:2])
    ends = np.linalg.norm((a.net - b.net) / span, axis=1).max()
    reversed_ends = np.linalg.norm((a.net - b.net[::-1]) / span, axis=1).max()
    return (np.abs(a.box - b.box) <= np.maximum(.025, .20 * np.tile(span, 2))).all() and min(
        ends, reversed_ends) <= .32


def _invalid_constant(value):
    raise ValueError("非有限 JSON 数值")


def _consensus(content, indices, reference):
    if len(content) > 64_000:
        raise ValueError("标定响应过长")
    body = json.loads(content, object_pairs_hook=_object, parse_constant=_invalid_constant)
    if not isinstance(body, dict):
        raise ValueError("标定响应必须为对象")
    if "frames" not in body:
        if type(body.get("frame_index", reference)) is not int or body.get("frame_index", reference) != reference:
            raise ValueError("单帧响应与预览帧不匹配")
        reading = _reading(body, reference)
        return reading, [reading]
    rows = body["frames"]
    if body.keys() != {"frames"} or not isinstance(rows, list) or not 2 <= len(rows) <= len(indices):
        raise ValueError("标定帧列表无效")
    valid, seen = [], set()
    for row in rows:
        index = row.get("frame_index") if isinstance(row, dict) else None
        if type(index) is not int or index not in indices or index in seen:
            raise ValueError("标定帧号无效")
        seen.add(index)
        try:
            valid.append(_reading(row, index))
        except ValueError:
            continue
    if len(valid) < 2:
        raise ValueError("有效标定帧不足")
    groups = [[other for other in valid if _matches(reading, other)] for reading in valid]
    group = max(groups, key=lambda items: (len(items), sum(item.confidence for item in items)))
    if len(group) <= len(rows) / 2:
        raise ValueError("不同帧的标定不一致")
    anchor = min(group, key=lambda item: (abs(item.index - reference), -len(item.players), -item.confidence))
    return anchor, group


def _court(reading, group, width, height):
    scale = np.array((width, height))
    box = np.median([item.box for item in group], axis=0)
    quads = [(item.polygon - item.box[:2]) / (item.box[2:] - item.box[:2])
             for item in group if item.polygon is not None]
    quad = local_court._rectangle(box)
    if quads:
        try:
            quad = _polygon(np.median(quads, axis=0) * (box[2:] - box[:2]) + box[:2])
        except ValueError:
            pass
    nets = [item.net if np.linalg.norm(item.net - reading.net) <= np.linalg.norm(item.net[::-1] - reading.net)
            else item.net[::-1] for item in group]
    net = np.median(nets, axis=0)
    view = reading.view
    orientation = view
    if view == "oblique":
        dx, dy = np.abs(net[1] - net[0]) / (box[2:] - box[:2])
        orientation = "side" if dy >= dx else "end"
    quad, posts = quad * scale, net * scale
    box = local_court._bounds(quad)
    net_x, net_top = map(float, posts.mean(axis=0))
    lift = max(1., .10 * abs(posts[1, 0] - posts[0, 0]), .04 * (box[2] - box[0]))
    table_y = float(min(box[3], max(quad[:, 1].mean(), net_top + lift)))
    if table_y <= net_top:
        raise ValueError("网顶未在台面上方")
    confidence = float(np.median([item.confidence for item in group]))
    zones = local_court._player_zones(quad, orientation, width, height)
    envelope = local_court._ball_envelope(box, orientation, width, height, net_top, (), confidence)

    def clipped(rect):
        return tuple(map(float, np.clip(rect, 0, (width, height) * 2)))

    return CourtGeometry(width, height, tuple(map(tuple, quad.tolist())), clipped(box), table_y,
                         net_x, net_top, tuple(map(tuple, posts.tolist())), confidence, orientation,
                         tuple(map(clipped, zones)), clipped(envelope), "api_vision", view)


def _vote(values, fallback):
    counts = Counter(value for value in values if value != "unknown")
    top = counts.most_common(2)
    return top[0][0] if top and (len(top) == 1 or top[0][1] > top[1][1]) else fallback


def _clothing(image, box):
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    left, right = x1 + .22 * width, x2 - .22 * width

    def row(ratio):
        y = y1 + ratio * height
        return np.array(((left, y), (right, y)))

    upper = _clothing_histogram(image, row(.18), row(.55), .18, .78)
    lower = _clothing_histogram(image, row(.52), row(.77), .12, .62)
    return PlayerClothingProfile(upper, lower, samples=1, locked=upper is not None and lower is not None)


def _anchor(reading, group, image, scene_id, court, limit):
    preview = image.copy()
    draw_court(preview, court)
    anchor = PreviewAnchor(reading.index, scene_id, preview, [], court)
    players = []
    for player in reading.players.values():
        observations = [item.players[player.slot] for item in group if player.slot in item.players]
        if len(observations) <= len(group) / 2:
            continue
        side = _vote([item.side for item in observations], player.side)
        peers = [item for item in observations if item.side == side]
        # 稳定的服装描述可在两个编号交错时排除颜色完全不同的观测。
        matching = [item for item in peers if not all(a != b and "unknown" not in (a, b)
                                                     for a, b in zip(item.colors, player.colors))]
        hand = _vote([item.hand for item in matching], "unknown")
        # 只融合位置相近的观测，快速移动时保留锚点帧位置。
        size = player.box[2:] - player.box[:2]
        nearby = [item.box for item in matching
                  if np.all(np.abs(item.box - player.box) <= np.tile(size * .30, 2))]
        box = np.median(nearby, axis=0)
        players.append((box, side, hand, len(observations)))
    players.sort(key=lambda item: (-item[3], -float(np.prod(item[0][2:] - item[0][:2]))))
    players = sorted(players[:limit], key=lambda item: (float(item[0][::2].mean()), item[0][1]))
    scale = (court.width, court.height) * 2
    for number, (box, side, hand, _) in enumerate(players, 1):
        x1, y1, x2, y2 = pixels = tuple(map(float, box * scale))
        center = ((x1 + x2) / 2, y1 + .42 * (y2 - y1))
        x, y, u, v = np.rint(box * ((court.width - 1, court.height - 1) * 2)).astype(int)
        cv2.rectangle(preview, (x, y), (u, v), (65, 225, 255), 2)
        cv2.putText(preview, str(number), (x, max(18, y - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    .65, (65, 225, 255), 2, cv2.LINE_AA)
        anchor.ids.append(number)
        anchor.boxes[number], anchor.centers[number] = pixels, center
        anchor.clothing[number] = _clothing(image, box)
        anchor.positions[number], anchor.handedness[number] = side, hand
    return anchor


def calibrate_scene(video_path, frame_span, config, *, scene_id=1, anchor_frame=None) -> ApiCalibrationResult:
    """从当前机位生成可供跟踪器和预览复用的台网与球员锚点。"""
    provider = config.api
    indices = ()
    if not provider.supports_vision:
        return ApiCalibrationResult(reason=_NO_VISION, vision_unsupported=True)
    if not provider.get_key():
        return ApiCalibrationResult(reason="未配置 API Key。")
    try:
        indices, reference = _candidate_frames(video_path, frame_span, anchor_frame)
        if not indices:
            return ApiCalibrationResult(reason="当前机位的清晰标定帧不足。")
        frames = {index: read_frame_at(video_path, frame_index=index) for index in indices}
        image = frames[reference]
        if any(frame.shape != image.shape for frame in frames.values()):
            return ApiCalibrationResult(reason="当前机位的标定帧尺寸不一致。")
        messages = _messages(frames, reference)
    except (OSError, ValueError, RuntimeError, TypeError, cv2.error):
        return ApiCalibrationResult(reason="无法读取或编码标定帧。", frame_indices=indices)
    try:
        content = chat_completion(provider, messages)
    except ApiError as error:
        return ApiCalibrationResult(reason=str(error), frame_indices=indices,
                                    vision_unsupported=isinstance(error, VisionUnsupported))
    try:
        reading, group = _consensus(content, indices, reference)
        height, width = image.shape[:2]
        court = _court(reading, group, width, height)
        anchor = _anchor(reading, group, frames[reading.index], scene_id, court, config.max_players)
        return ApiCalibrationResult(court=court, anchor=anchor, frame_indices=indices)
    except (ValueError, TypeError, OverflowError, RecursionError, cv2.error):
        return ApiCalibrationResult(reason=_BAD_RESPONSE, frame_indices=indices)
