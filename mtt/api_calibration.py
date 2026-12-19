"""共享 Chat Completions 请求和单机位视觉标定。"""

import base64
import json
import os
import tomllib
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import cv2
import numpy as np
import requests

from . import court as local_court
from .models import (ApiCalibrationResult, ApiProviderConfig, ClipConfig, CourtGeometry, FrameSpan,
                     PlayerClothingProfile, PreviewAnchor, _session_key, infer_model_vision)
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
_MISSING_BASE_URL = "未配置 API Base URL（可填写地址、设置 SUB2API_BASE_URL 或使用本机 Codex 配置）。"
_TEXT_ONLY_WARNING = (
    "当前模型仅支持纯文本（无多模态图片输入），无法解锁「API 关键帧台桌与球员看图标定」"
    "和「多拍画面三联图视觉技术精判」；台桌与球员将自动由本地 GPU 识别，"
    "API 仅用于技术数值复核与教练点评。"
)
_VISION_UNLOCKED = [
    "API 关键帧台桌与球员看图标定",
    "多拍画面三联图视觉技术精判",
    "15 类技术数值复核",
    "AI 教练深度点评",
]
_TEXT_UNLOCKED = [
    "15 类技术数值复核（纯文本特征）",
    "AI 教练深度点评",
]
_TEXT_LOCKED = [
    "API 关键帧台桌与球员看图标定",
    "多拍画面三联图视觉技术精判",
]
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


@dataclass(frozen=True)
class _RuntimeProvider:
    base_url: str
    api_key: str
    extra_headers: dict[str, str]
    local_config_detected: bool
    secrets: tuple[str, ...]


def _read_codex_custom_config() -> dict:
    try:
        config_path = Path.home() / ".codex" / "config.toml"
        if not config_path.is_file():
            return {}
        with config_path.open("rb") as handle:
            parsed = tomllib.load(handle)
        providers = parsed.get("model_providers") if isinstance(parsed, dict) else None
        custom = providers.get("custom") if isinstance(providers, dict) else None
        return custom if isinstance(custom, dict) else {}
    except (OSError, tomllib.TOMLDecodeError, ValueError, TypeError):
        return {}


def _resolve_runtime_provider(provider: ApiProviderConfig) -> _RuntimeProvider:
    """仅在请求当刻于内存中解析提供商地址与凭据，绝不回写配置或外泄。"""
    if provider.provider != "sub2api":
        key = provider.get_key()
        return _RuntimeProvider(provider.base_url, key, {}, False, (key,) if key else ())

    codex = _read_codex_custom_config()
    raw_codex_url = codex.get("base_url")
    codex_url = raw_codex_url.strip() if isinstance(raw_codex_url, str) else ""
    raw_codex_key = codex.get("experimental_bearer_token")
    codex_key = raw_codex_key.strip() if isinstance(raw_codex_key, str) else ""
    raw_headers = codex.get("http_headers")
    codex_headers = (
        {k.strip(): v.strip() for k, v in raw_headers.items()
         if isinstance(k, str) and isinstance(v, str) and k.strip()}
        if isinstance(raw_headers, dict) else {}
    )

    explicit_url = provider.base_url.strip()
    env_url = os.environ.get("SUB2API_BASE_URL", "").strip()
    base_url = explicit_url or env_url or codex_url
    used_codex_url = not explicit_url and not env_url and bool(codex_url)

    session_key = _session_key.get()
    env_key = os.environ.get(provider.api_key_env, "").strip()
    api_key = session_key or env_key or codex_key
    used_codex_key = not session_key and not env_key and bool(codex_key)

    extra_headers = codex_headers if (used_codex_url or used_codex_key) and codex_headers else {}
    local_detected = bool(env_url or codex_url or codex_key)
    secrets = tuple(dict.fromkeys(
        item for item in (api_key, codex_key, codex_url, env_url, *codex_headers.values()) if item
    ))
    return _RuntimeProvider(base_url, api_key, extra_headers, local_detected, secrets)


def _normalize_base_url(url: str, *, auto_v1: bool = False) -> tuple[str, str]:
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
    clean = url.rstrip("/")
    raw_path = parsed.path.rstrip("/")
    if auto_v1 and not raw_path:
        clean += "/v1"
        raw_path = "/v1"
    return clean, raw_path


def _endpoint(provider, resolved: _RuntimeProvider | None = None):
    resolved = resolved or _resolve_runtime_provider(provider)
    url = resolved.base_url
    if not url or not provider.model:
        raise ApiError("未配置 API 地址或模型。")
    path, raw_path = _normalize_base_url(url, auto_v1=(provider.provider == "sub2api"))
    return path if raw_path.endswith("/chat/completions") else path + "/chat/completions"


def _models_endpoint(provider: ApiProviderConfig, resolved: _RuntimeProvider | None = None) -> str:
    resolved = resolved or _resolve_runtime_provider(provider)
    path, raw_path = _normalize_base_url(resolved.base_url, auto_v1=(provider.provider == "sub2api"))
    if raw_path.endswith("/chat/completions"):
        return path[:-len("/chat/completions")] + "/models"
    return path if raw_path.endswith("/models") else path + "/models"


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
    resolved = _resolve_runtime_provider(provider)
    endpoint = _endpoint(provider, resolved)
    key = resolved.api_key
    if not key:
        raise ApiError("未配置 API Key。")
    headers = {"Authorization": "Bearer " + key}
    if resolved.extra_headers:
        headers = {**resolved.extra_headers, **headers}
    timeout = (5, 75) if images else (3, 20)
    try:
        # requests.post 也是旧教练测试使用的补丁入口。
        response = requests.post(endpoint, headers=headers,
                                 json={"model": provider.model, "messages": messages},
                                 timeout=timeout, allow_redirects=False)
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
            cleaned = content.strip()
            for secret in resolved.secrets:
                cleaned = cleaned.replace(secret, "[已隐藏]")
            return cleaned
    except requests.Timeout:
        failure = "API 请求超时。"
    except (requests.RequestException, OSError):
        failure = "API 请求失败。"
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError):
        failure = "API 返回的消息结构无效。"
    else:
        failure = "API 返回的消息为空。"
    raise ApiError(failure)


def _vision_feature_summary(supports_vision: bool) -> tuple[list[str], list[str], str | None]:
    if supports_vision:
        return list(_VISION_UNLOCKED), [], None
    return list(_TEXT_UNLOCKED), list(_TEXT_LOCKED), _TEXT_ONLY_WARNING


def _probe_result(*, connected: bool, started: float, local_config_detected: bool,
                  models: list[str], selected_model: str, supports_vision: bool,
                  model_capabilities: dict[str, dict[str, bool]], error: str | None) -> dict:
    unlocked, locked, warning = _vision_feature_summary(supports_vision)
    return {
        "connected": connected,
        "latency_ms": round(max(0.0, (perf_counter() - started) * 1000.0), 1),
        "local_config_detected": local_config_detected,
        "models": models,
        "selected_model": selected_model,
        "supports_vision": supports_vision,
        "model_capabilities": model_capabilities,
        "unlocked_features": unlocked,
        "locked_features": locked,
        "vision_warning": warning,
        "error": error,
    }


def probe_api_provider(provider: ApiProviderConfig, *, verify_vision: bool = False) -> dict:
    """探测 API 连通性、拉取可用模型列表并判定多模态视觉能力（不返回任何 URL 或密钥）。"""
    started = perf_counter()
    resolved = _resolve_runtime_provider(provider)
    selected_model = provider.model.strip()
    supports_vision = infer_model_vision(provider.provider, selected_model, provider.vision_capable)

    if not resolved.base_url:
        return _probe_result(
            connected=False, started=started, local_config_detected=resolved.local_config_detected,
            models=[], selected_model=selected_model, supports_vision=supports_vision,
            model_capabilities={}, error=_MISSING_BASE_URL,
        )
    try:
        models_url = _models_endpoint(provider, resolved)
    except ApiError as exc:
        return _probe_result(
            connected=False, started=started, local_config_detected=resolved.local_config_detected,
            models=[], selected_model=selected_model, supports_vision=supports_vision,
            model_capabilities={}, error=str(exc),
        )
    if not resolved.api_key:
        return _probe_result(
            connected=False, started=started, local_config_detected=resolved.local_config_detected,
            models=[], selected_model=selected_model, supports_vision=supports_vision,
            model_capabilities={}, error="未配置 API Key。",
        )

    headers = {"Authorization": "Bearer " + resolved.api_key}
    if resolved.extra_headers:
        headers = {**resolved.extra_headers, **headers}

    models: list[str] = []
    error: str | None = None
    try:
        response = requests.get(models_url, headers=headers, timeout=(3, 10), allow_redirects=False)
        status = getattr(response, "status_code", None)
        if isinstance(status, int) and 300 <= status < 400:
            return _probe_result(
                connected=False, started=started, local_config_detected=resolved.local_config_detected,
                models=[], selected_model=selected_model, supports_vision=supports_vision,
                model_capabilities={}, error="API 返回重定向，已取消请求。",
            )
        if status in (404, 405):
            try:
                chat_completion(provider, [{"role": "user", "content": "ping"}])
            except ApiError as exc:
                return _probe_result(
                    connected=False, started=started, local_config_detected=resolved.local_config_detected,
                    models=[], selected_model=selected_model, supports_vision=supports_vision,
                    model_capabilities={}, error=str(exc),
                )
            models = [selected_model] if selected_model else []
        elif status in (401, 403):
            return _probe_result(
                connected=False, started=started, local_config_detected=resolved.local_config_detected,
                models=[], selected_model=selected_model, supports_vision=supports_vision,
                model_capabilities={}, error="API 鉴权失败，请检查 API Key。",
            )
        elif isinstance(status, int) and status >= 400:
            return _probe_result(
                connected=False, started=started, local_config_detected=resolved.local_config_detected,
                models=[], selected_model=selected_model, supports_vision=supports_vision,
                model_capabilities={}, error=f"API 服务返回错误（HTTP {status}）。",
            )
        else:
            response.raise_for_status()
            body = response.json()
            rows = body.get("data") if isinstance(body, dict) else None
            if not isinstance(rows, list):
                raise ValueError("模型列表格式无效")
            seen: set[str] = set()
            for item in rows:
                mid = item.get("id") if isinstance(item, dict) else (item if isinstance(item, str) else None)
                if isinstance(mid, str):
                    mid = mid.strip()
                    if mid and mid not in seen:
                        seen.add(mid)
                        models.append(mid)
    except requests.Timeout:
        return _probe_result(
            connected=False, started=started, local_config_detected=resolved.local_config_detected,
            models=[], selected_model=selected_model, supports_vision=supports_vision,
            model_capabilities={}, error="API 连接超时。",
        )
    except (requests.RequestException, OSError):
        return _probe_result(
            connected=False, started=started, local_config_detected=resolved.local_config_detected,
            models=[], selected_model=selected_model, supports_vision=supports_vision,
            model_capabilities={}, error="API 连接失败。",
        )
    except (ValueError, KeyError, TypeError):
        return _probe_result(
            connected=False, started=started, local_config_detected=resolved.local_config_detected,
            models=[], selected_model=selected_model, supports_vision=supports_vision,
            model_capabilities={}, error="API 返回的模型列表格式无效。",
        )

    selected_model = selected_model or (models[0] if models else "")
    model_capabilities = {
        mid: {"vision": infer_model_vision(provider.provider, mid, None)}
        for mid in models
    }
    supports_vision = infer_model_vision(provider.provider, selected_model, provider.vision_capable)

    if verify_vision and selected_model:
        probe_image = np.full((64, 64, 3), 208, dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", probe_image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            data_url = "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")
            probe_target = replace(provider, model=selected_model)
            try:
                chat_completion(probe_target, [{"role": "user", "content": [
                    {"type": "text", "text": "ping"},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ]}])
            except VisionUnsupported:
                supports_vision = False
                if selected_model in model_capabilities:
                    model_capabilities[selected_model] = {"vision": False}
            except ApiError as exc:
                error = str(exc)

    return _probe_result(
        connected=True, started=started, local_config_detected=resolved.local_config_detected,
        models=models, selected_model=selected_model, supports_vision=supports_vision,
        model_capabilities=model_capabilities, error=error,
    )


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

    def clipped_points(points):
        return tuple(tuple(map(float, point)) for point in np.clip(points, 0, (width, height)))

    table_polygon = local_court.order_table_polygon(clipped_points(quad))
    clipped_posts = clipped_points(posts)
    net_polygon = local_court._net_polygon_from_posts(clipped_posts, table_y, width=width, height=height)
    if len(net_polygon) != 4:
        fallback_posts = ((float(net_x), float(net_top)), (float(net_x), float(net_top)))
        net_polygon = local_court._net_polygon_from_posts(fallback_posts, table_y, width=width, height=height)

    return CourtGeometry(width, height, table_polygon, clipped(box), table_y,
                         net_x, net_top, clipped_posts, confidence, orientation,
                         tuple(map(clipped, zones)), clipped(envelope), "api_vision", view,
                         **local_court._geometry_kwargs(net_polygon))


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
    if not _resolve_runtime_provider(provider).api_key:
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
