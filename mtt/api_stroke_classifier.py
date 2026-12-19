"""按原片帧发送球员裁剪图与本地逐拍特征，校验精判结果。"""

import base64
import contextvars
import json
import math
from concurrent.futures import ThreadPoolExecutor
from bisect import bisect_left
from collections import Counter
from itertools import islice
from operator import attrgetter

import cv2
import numpy as np

from . import api_calibration
from .models import MEDIAPIPE_LANDMARK_NAMES, ProgressUpdate, TECHNIQUES
from .reporting import _json_value
from .video import read_frame_at, read_frames_at


_BATCH_SIZE = 5
_PANEL_SIZE = 224
_PHASES = ("backswing", "impact", "follow_through")
_FRAME_INDEX = attrgetter("frame_index")
_CROP_POINTS = ("nose", *MEDIAPIPE_LANDMARK_NAMES[11:])
_SYSTEM = (
    "你是乒乓球技术分析教练。按本地特征表逐拍精判，图像存在时按从左到右"
    "的引拍、触球、随挥观察。保持已知的正反手粗类。依据可观察的姿态与球路，"
    "证据不足可省略该拍。用中文给出依据和具体建议。仅返回 JSON 对象，格式为"
    '{"strokes":[{"id":1,"technique":"forehand_loop","confidence":0.8,'
    '"evidence":"依据","advice":"建议"}]}。id 必须对应输入，confidence 为 0 到 1。'
)


def _phase_frames(stroke):
    before = stroke.phases.get("backswing", (stroke.start_frame, stroke.impact_frame - 1))
    after = stroke.phases.get("follow_through", (stroke.impact_frame + 1, stroke.end_frame))
    if not (stroke.start_frame <= before[0] <= before[1] < stroke.impact_frame
            < after[0] <= after[1] <= stroke.end_frame):
        return None
    return ((before[0] + before[1]) // 2, stroke.impact_frame, (after[0] + after[1]) // 2)


def _roi(sequence, indices):
    points = []
    for index in indices:
        i = bisect_left(sequence.frames, index, key=_FRAME_INDEX)
        if i >= len(sequence.frames) or sequence.frames[i].frame_index != index:
            return None
        frame = sequence.frames[i]
        observed = [point for name in _CROP_POINTS if (point := frame.point(name)) is not None]
        if len(observed) < 3:
            return None
        points.extend((p.x, p.y) for p in observed)
    xs, ys = zip(*points)
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    if x1 == x2 or y1 == y2:
        return None
    dx, dy = .22 * (x2 - x1), .13 * (y2 - y1)
    return max(0., x1 - dx), max(0., y1 - dy), min(1., x2 + dx), min(1., y2 + dy)


def _triptych(path, sequence, indices, frame_cache=None, *, crop_rect=None):
    roi = _roi(sequence, indices)
    if roi is None:
        return None
    panels = []
    try:
        for index in indices:
            image = (frame_cache.get(index) if frame_cache is not None
                     else (read_frame_at(path, frame_index=index) if crop_rect is None
                           else read_frame_at(path, frame_index=index, crop_rect=crop_rect)))
            if image is None:
                return None
            height, width = image.shape[:2]
            x1, y1, x2, y2 = (int(roi[0] * width), int(roi[1] * height),
                              math.ceil(roi[2] * width), math.ceil(roi[3] * height))
            if x2 <= x1 or y2 <= y1:
                return None
            crop = image[y1:y2, x1:x2]
            scale = _PANEL_SIZE / max(crop.shape[:2])
            w, h = (max(1, round(size * scale)) for size in (crop.shape[1], crop.shape[0]))
            panel = np.zeros((_PANEL_SIZE, _PANEL_SIZE, 3), dtype=np.uint8)
            x, y = (_PANEL_SIZE - w) // 2, (_PANEL_SIZE - h) // 2
            panel[y:y+h, x:x+w] = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
            panels.append(panel)
        ok, jpeg = cv2.imencode(".jpg", np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 82])
    except (OSError, RuntimeError, ValueError, cv2.error):
        return None
    if ok:
        return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    return None


def _messages(batch, images):
    rows = []
    for number, player, stroke in batch:
        row = dict(id=number, player_id=player, scene_id=stroke.scene_id, rally_id=stroke.rally_id,
                   impact_frame=stroke.impact_frame, label=stroke.label, active_side=stroke.active_side,
                   local_technique=stroke.technique, features=stroke.technique_features)
        if number in images:
            row["image_frames"] = dict(zip(_PHASES, images[number][0]))
        rows.append(row)
    summary = json.dumps(_json_value({"techniques": TECHNIQUES, "strokes": rows}),
                         ensure_ascii=False, allow_nan=False)
    content = summary
    if images:
        content = [{"type": "text", "text": summary}]
        for number, (_, url) in images.items():
            content.extend([{"type": "text", "text": f"击球 id={number}"},
                            {"type": "image_url", "image_url": {"url": url}}])
    return [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": content}]


def _apply_response(content, batch, images):
    content = content.strip()
    if content.startswith(("```json\n", "```\n")) and content.endswith("```"):
        content = content.split("\n", 1)[1][:-3]
    result = json.loads(content)
    rows = result.get("strokes") if isinstance(result, dict) else result
    if not isinstance(rows, list):
        raise ValueError("逐拍结果格式无效")
    rows = [row for row in rows if isinstance(row, dict) and type(row.get("id")) is int]
    counts = Counter(row["id"] for row in rows)
    strokes = {number: stroke for number, _, stroke in batch}
    updated = 0
    for row in rows:
        number = row["id"]
        if counts[number] != 1 or number not in strokes:
            continue
        stroke = strokes[number]
        code, confidence, evidence, advice = (row.get(key) for key in
                                               ("technique", "confidence", "evidence", "advice"))
        if not isinstance(code, str) or code not in TECHNIQUES or code in ("unknown", "other"):
            continue
        if (stroke.label in ("forehand", "backhand")
                and code.startswith(("forehand_", "backhand_"))
                and not code.startswith(stroke.label + "_")):
            continue
        if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
            continue
        if not all(isinstance(value, str) and value.strip() for value in (evidence, advice)):
            continue
        stroke.technique = code
        stroke.technique_zh = TECHNIQUES[code]
        stroke.technique_confidence = float(confidence)
        stroke.technique_source = "api_vision" if number in images else "api_text"
        stroke.technique_evidence = evidence.strip()[:400]
        stroke.technique_advice = advice.strip()[:400]
        updated += 1
    return updated


def refine_strokes(path, sequences, strokes_by_player, config, progress_callback=None, *, crop_rect=None):
    """批量更新有效精判，返回可直接写入报告的安全提示。"""
    ordered = sorted(((player, stroke) for player, strokes in strokes_by_player.items()
                      for stroke in strokes), key=lambda entry: (entry[1].impact_frame, entry[0]))
    pending = ((number, player, stroke) for number, (player, stroke) in enumerate(ordered, 1))
    provider = config.api
    if ordered and not api_calibration._resolve_runtime_provider(provider).api_key:
        return ["未配置 API Key，逐拍技术沿用本地判定。"]
    use_vision = provider.supports_vision
    warnings = []
    unrefined = 0
    # 先固定批次，视觉模式下所有阶段帧只从视频解码一遍。
    batch_size = _BATCH_SIZE if use_vision else 32
    batches = []
    while batch := list(islice(pending, batch_size)):
        batches.append(batch)
    frame_cache = {}
    if use_vision and batches:
        all_indices = []
        for batch in batches:
            for _, player, stroke in batch:
                frames = _phase_frames(stroke)
                if frames is not None:
                    all_indices.extend(frames)
        if all_indices:
            try:
                frame_cache = (read_frames_at(path, all_indices) if crop_rect is None
                               else read_frames_at(path, all_indices, crop_rect=crop_rect))
            except (OSError, RuntimeError, ValueError):
                # 兼容旧的调用方和测试替换，真实视频仍走上面的单遍路径。
                for index in sorted(set(all_indices)):
                    try:
                        frame_cache[index] = (read_frame_at(path, frame_index=index) if crop_rect is None
                                              else read_frame_at(path, frame_index=index, crop_rect=crop_rect))
                    except (OSError, RuntimeError, ValueError):
                        pass

    def emit(percent, message, current, total):
        if progress_callback is not None:
            progress_callback(ProgressUpdate(percent, "API 细类技术精判", message,
                                             current, total, 0.0, None))

    total_batches = len(batches)
    completed = 0

    def make_request(batch, images):
        messages = _messages(batch, images)
        return api_calibration.chat_completion(provider, messages)

    def images_for(batch, enabled):
        if not enabled:
            return {}
        result = {}
        for number, player, stroke in batch:
            frames = _phase_frames(stroke)
            if frames is None:
                continue
            url = (_triptych(path, sequences[player], frames, frame_cache) if crop_rect is None
                   else _triptych(path, sequences[player], frames, frame_cache, crop_rect=crop_rect))
            if url:
                result[number] = frames, url
        return result

    def apply(batch, images, content):
        nonlocal unrefined
        unrefined += len(batch) - _apply_response(content, batch, images)

    if use_vision and batches:
        first = batches[0]
        first_images = images_for(first, True)
        emit(75.0, f"正在请求云端模型精判第 1 / {total_batches} 批（共 {len(ordered)} 拍）…", 0, total_batches)
        try:
            apply(first, first_images, make_request(first, first_images))
            completed = 1
        except api_calibration.VisionUnsupported:
            if not first_images:
                raise
            warnings.append("精判接口拒绝图像，已切换到纯文本特征。")
            use_vision = False
            if len(batches) > 1:
                # 纯文本上下文更大，合并剩余视觉批次，避免降级时重复请求。
                batches = [first, [row for batch in batches[1:] for row in batch]]
                total_batches = len(batches)
        except api_calibration.ApiError:
            warnings.append("精判接口不可用，未更新的击球沿用本地细分。")
            unrefined += len(first)
            batches = []
        except (ValueError, TypeError, RecursionError):
            unrefined += len(first)
            completed = 1

    if use_vision and completed < total_batches:
        remaining = batches[completed:]
        # 首批已确认支持视觉后，剩余批次在两个工作线程中并发请求。
        requests = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            for offset, batch in enumerate(remaining, completed):
                images = images_for(batch, True)
                emit(75.0 + 8.5 * offset / total_batches,
                     f"正在请求云端模型精判第 {offset + 1} / {total_batches} 批（共 {len(ordered)} 拍）…",
                     offset, total_batches)
                context = contextvars.copy_context()
                requests.append((offset, batch, images,
                                 pool.submit(context.run, make_request, batch, images)))
            for offset, batch, images, future in requests:
                try:
                    apply(batch, images, future.result())
                except api_calibration.VisionUnsupported:
                    warnings.append("精判接口拒绝图像，已切换到纯文本特征。")
                    use_vision = False
                    unrefined += len(batch)
                    break
                except api_calibration.ApiError:
                    warnings.append("精判接口不可用，未更新的击球沿用本地细分。")
                    unrefined += len(batch)
                except (ValueError, TypeError, RecursionError):
                    unrefined += len(batch)
                completed = offset + 1
                emit(75.0 + 8.5 * completed / total_batches,
                     f"已完成云端模型精判第 {completed} / {total_batches} 批", completed, total_batches)

    if not use_vision and batches:
        start = completed if completed else 0
        for index, batch in enumerate(batches[start:], start):
            emit(75.0 + 8.5 * index / total_batches,
                 f"正在请求云端模型精判第 {index + 1} / {total_batches} 批（共 {len(ordered)} 拍）…",
                 index, total_batches)
            try:
                apply(batch, {}, make_request(batch, {}))
            except api_calibration.ApiError:
                warnings.append("精判接口不可用，未更新的击球沿用本地细分。")
                unrefined += len(batch)
                break
            except (ValueError, TypeError, RecursionError):
                unrefined += len(batch)
            completed = index + 1
            emit(75.0 + 8.5 * completed / total_batches,
                 f"已完成云端模型精判第 {completed} / {total_batches} 批", completed, total_batches)
    if unrefined:
        warnings.append(f"{unrefined} 拍缺少有效精判结果，已保留本地细分。")
    return warnings
