"""在原片时间轴上扫描镜头、回合和跳过段。"""

import math
import re
from time import perf_counter
from contextlib import closing
from dataclasses import dataclass, field, replace
from decimal import Decimal
from enum import Enum, auto

import cv2
import numpy as np

from .models import (ClipConfig, CourtGeometry, FrameSpan, RallySegment, SceneSegment,
                     ProgressUpdate, VideoScanResult, skipped_idle_seconds)
from .scene import (
    _Observation, _align, _camera_transform, _cut_score, _refine_cut,
    _slow_cadence, _thumbnail, _without_flashes,
)
from .video import probe_video, read_frame_at, sample_video


_ALIGNMENT_TOLERANCE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def parse_timecode(text):
    """解析秒数、MM:SS 或 HH:MM:SS，秒字段可带小数。"""
    if not isinstance(text, str):
        raise ValueError("时间码须为字符串")
    parts = text.strip().split(":")
    if (len(parts) > 3 or not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", parts[-1])
            or any(not re.fullmatch(r"[0-9]+", part) for part in parts[:-1])):
        raise ValueError("时间码须为秒数、MM:SS 或 HH:MM:SS")
    seconds = float(parts[-1])
    if (len(parts) > 1 and seconds >= 60) or (len(parts) == 3 and float(parts[1]) >= 60):
        raise ValueError("带冒号的时间码中，秒和小时后的分钟须小于 60")
    for power, part in enumerate(reversed(parts[:-1]), 1):
        seconds += float(part) * 60**power
    if not math.isfinite(seconds):
        raise ValueError("时间码须为有限秒数")
    return seconds


def format_timecode(seconds):
    """格式化为 HH:MM:SS.mmm，并处理毫秒进位。"""
    if not 0 <= seconds < math.inf:
        raise ValueError("时间须为非负有限秒数")
    whole, fraction = divmod(round(Decimal(str(seconds)) * 1000), 1000)
    minutes, second = divmod(whole, 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours:02d}:{minute:02d}:{second:02d}.{fraction:03d}"


@dataclass
class _Activity:
    start: int
    end: int
    score: float
    onset: bool
    sustain: bool
    single: bool
    strong: bool = False


@dataclass
class _Preview:
    index: int
    court: CourtGeometry | None
    net: float
    people: int
    sharpness: float

    @property
    def quality(self):
        confidence = self.court.confidence if self.court else 0.
        return (self.court is not None, self.people, self.net + confidence, self.sharpness)


@dataclass
class _Shot:
    start: int
    end: int = 0
    previews: list[_Preview] = field(default_factory=list)
    activity: list[_Activity] = field(default_factory=list)
    moving_samples: int = 0


def _region(array, rect):
    height, width = array.shape[:2]
    x1, y1, x2, y2 = map(round, rect)
    return array[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]


def _zones(observation):
    if observation.layout:
        layout = observation.layout[0]
        return layout.table_bbox, layout.player_zones
    h, w = observation.image.shape[:2]
    return ((.24*w, .48*h, .76*w, .70*h),
            ((.02*w, .24*h, .34*w, .88*h), (.66*w, .24*h, .98*w, .88*h)))


def _preview(observation):
    if observation.dark or observation.white:
        return None
    gray = observation.gray
    sy, sx = np.divide(gray.shape, observation.image.shape[:2])
    _, zones = _zones(observation)
    people = 0
    for zone in zones:
        area = _region(gray, np.multiply(zone, (sx, sy, sx, sy)))
        if not area.size:
            continue
        edges = cv2.Canny(area, 45, 115)
        joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
        contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            _, _, width, height = cv2.boundingRect(contour)
            if .13 * gray.shape[0] < height and .16 < width / height < 1.5:
                people += 1
                break
    layout, net = observation.layout or (None, 0.)
    sharpness = float(min(2500., cv2.Laplacian(gray, cv2.CV_32F).var()))
    return _Preview(observation.index, layout, float(net), people, sharpness)


def _ball_candidate(image, delta, valid, rect):
    color = _region(image, rect)
    change = _region(delta, rect)
    if not color.size:
        return False
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
    hue, sat, value = cv2.split(hsv)
    bright = (value > 170) & ((sat < 78) | ((hue >= 4) & (hue <= 33) & (sat > 95)))
    mask = np.uint8(bright & (change > 22) & _region(valid, rect))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    unit = max(.5, image.shape[0] / 480)
    for x, y, w, h, area in stats[1:]:
        if (max(w, h) > 19*unit or min(w, h) < max(2, 2*unit) or area < 4*unit*unit
                or not .55 <= w/h <= 2.1 or area < .48*w*h):
            continue
        patch = value[max(0, y-2):y+h+2, max(0, x-2):x+w+2]
        if float(value[y:y+h, x:x+w].mean()) - float(np.median(patch)) > 13:
            return True
    return False


def _activity(previous, current, transform, config):
    blank = _Activity(previous.index + 1, current.index + 1, 0., False, False, False)
    if previous.dark or previous.white or current.dark or current.white:
        return blank
    old = cv2.cvtColor(previous.image, cv2.COLOR_BGR2GRAY)
    new = cv2.cvtColor(current.image, cv2.COLOR_BGR2GRAY)
    old, valid = _align(old, transform, previous.gray.shape)
    delta = new.astype(np.int16) - old
    exposure = int(np.median(delta[::8, ::8]))
    delta -= exposure
    if transform is None:
        residual = np.abs(cv2.GaussianBlur(delta, (3, 3), 0))
        brighter = delta
    else:
        # 亚像素插值会在台边和球衣轮廓留下细亮斑，给配准留一个像素容差。
        old_smooth = cv2.GaussianBlur(old, (3, 3), 0)
        new_smooth = cv2.GaussianBlur(new, (3, 3), 0).astype(np.int16) - exposure
        high = cv2.dilate(old_smooth, _ALIGNMENT_TOLERANCE)
        low = cv2.erode(old_smooth, _ALIGNMENT_TOLERANCE)
        residual = np.maximum(new_smooth - high, low - new_smooth)
        brighter = new.astype(np.int16) - cv2.dilate(old, _ALIGNMENT_TOLERANCE) - exposure
        valid = cv2.erode(np.uint8(valid), _ALIGNMENT_TOLERANCE).astype(bool)
    moving = (residual > 17) & valid
    if not .00002 <= moving.mean() <= .27:
        return blank
    box, zones = _zones(current if current.layout or not previous.layout else previous)
    h, w = new.shape
    x1, y1, x2, y2 = box
    table_region = (x1, y1 - .26*h, x2, y2 + .07*h)
    reach = (x1 - .09*w, y1 - .30*h, x2 + .09*w, y2 + .09*h)

    def density(rect):
        area = _region(moving, rect)
        return float(area.mean()) if area.size else 0.

    table_motion = density(table_region)
    side_motion = sorted((density(zone) for zone in zones), reverse=True)
    side, opponent = side_motion
    ball = _ball_candidate(current.image, brighter, valid, reach)
    known = bool(current.layout or previous.layout)
    solo = config.preset == "solo_multiball"
    active_side = side >= .012
    near_table = table_motion >= .005
    # 台面失检时要求在预计球路附近出现独立证据。
    local_action = active_side and near_table and (known or opponent >= .006 or ball)
    exchange = active_side and opponent >= .009 and (known or near_table)
    stroke = active_side and side >= .035 and (ball or table_motion >= .018)
    ball_action = ball and (side >= .004 or known)
    onset = local_action or exchange or ball_action or (solo and stroke)
    sustain = onset or (known and side >= .007 and table_motion >= .002)
    single = (ball and side >= .005) or (known and stroke and table_motion >= .026)
    strong = single or (local_action and side >= .019 and table_motion >= .009)
    strong |= exchange and (table_motion >= .005 or opponent >= .018)
    score = min(1., .24 * min(1., table_motion / .018) + .33 * min(1., side / .036)
                + .12 * min(1., opponent / .019) + .31 * ball)
    return _Activity(blank.start, blank.end, score, onset, sustain, single, strong)


class _State(Enum):
    IDLE = auto()
    POSSIBLE_START = auto()
    PLAYING = auto()
    POSSIBLE_END = auto()


@dataclass(frozen=True)
class _Play:
    start: int
    end: int
    score: float
    short: bool = False
    keep_smart: bool = True
    keep_fast: bool = True


def _find_plays(activity, fps, config):
    state = _State.IDLE
    run, plays = [], []
    release = min(.35, config.idle_gap_sec) * fps

    def finish():
        if not run:
            return
        start, end = run[0].start, run[-1].end
        short = end - start < config.min_rally_sec * fps or len(run) == 1
        credible_single = config.preset != "match" and any(item.single for item in run)
        strong = sum(item.strong for item in run) >= 2
        plays.append(_Play(start, end, max(item.score for item in run), short,
                           not short or credible_single, (strong and not short) or credible_single))
        run.clear()

    for item in activity:
        if state == _State.POSSIBLE_START and not item.sustain:
            finish()
            state = _State.IDLE
        if state == _State.POSSIBLE_END and item.start - run[-1].end > release:
            finish()
            state = _State.IDLE
        if state == _State.IDLE:
            if item.onset:
                run.append(item)
                state = _State.POSSIBLE_START
        elif item.sustain:
            run.append(item)
            state = _State.PLAYING
        else:
            state = _State.POSSIBLE_END
    finish()
    return plays


def _merge_plays(plays, shot, config, fps):
    merged = []
    before = math.ceil(config.pad_before_sec * fps)
    after = math.ceil(config.pad_after_sec * fps)
    gap = config.idle_gap_sec * fps
    last_end = shot.start
    for play in (item for item in plays if item.keep_smart):
        item = _Play(max(shot.start, play.start - before), min(shot.end, play.end + after),
                     play.score, play.short, play.keep_smart, play.keep_fast)
        if merged and (play.start - last_end <= gap or item.start <= merged[-1].end):
            previous = merged.pop()
            item = _Play(previous.start, max(previous.end, item.end),
                         max(previous.score, item.score), previous.short and item.short,
                         True, previous.keep_fast or item.keep_fast)
        merged.append(item)
        last_end = play.end
    return merged


def _scan_shots(path, span, info, config, sample_fps, progress_callback=None):
    shots, shot, previous = [], _Shot(span.start_frame), None
    started = perf_counter() if progress_callback is not None else 0.0
    total = len(span) if progress_callback is not None else 0
    if progress_callback is not None:
        progress_callback(ProgressUpdate(0.0, "粗扫阶段", "开始扫描视频帧", 0, total, 0.0, None))

    def with_last(frames):
        index = span.start_frame - 1
        for index, _, image in frames:
            yield _Observation(index, _thumbnail(image))
        if index < span.end_frame - 1:
            last = span.end_frame - 1
            yield _Observation(last, _thumbnail(read_frame_at(path, frame_index=last)))

    with closing(sample_video(path, frame_span=span, sample_fps=sample_fps)) as frames:
        for current in _without_flashes(with_last(frames), info.fps):
            if progress_callback is not None:
                done = min(total, max(0, current.index - span.start_frame + 1))
                elapsed = max(perf_counter() - started, 1e-9)
                fps = done / elapsed
                eta = (total - done) / fps if fps > 0 else None
                progress_callback(ProgressUpdate(15.0 * done / total if total else 15.0,
                                                 "粗扫阶段", f"已扫描 {done} / {total} 帧",
                                                 done, total, fps, eta))
            if previous is not None:
                transform = _camera_transform(previous.gray, current.gray)
                cut = None
                if config.detect_scene_cuts and _cut_score(previous, current, transform):
                    cut = _refine_cut(path, previous, current, info.fps, span.end_frame)
                if cut is None:
                    if transform is not None:
                        h, w = current.gray.shape
                        dx, dy = transform[:, 2]
                        if math.hypot(dx / w, dy / h) > .055 or abs(1 - transform[0, 0]) > .07:
                            shot.moving_samples += 1
                    shot.activity.append(_activity(previous, current, transform, config))
                else:
                    shot.end = cut
                    shots.append(shot)
                    shot = _Shot(cut)
            candidate = _preview(current)
            if candidate is not None:
                shot.previews.append(candidate)
            previous = current
    shot.end = span.end_frame
    shots.append(shot)
    return shots


def _original_court(court, info):
    if court is None or (court.width, court.height) == (info.width, info.height):
        return court
    sx, sy = info.width / court.width, info.height / court.height

    def scale_rect(rect):
        return tuple(float(x * scale) for x, scale in zip(rect, (sx, sy, sx, sy)))

    return replace(court, width=info.width, height=info.height,
                   table_polygon=tuple((x*sx, y*sy) for x, y in court.table_polygon),
                   table_bbox=scale_rect(court.table_bbox), table_y=court.table_y * sy,
                   net_x=court.net_x * sx, net_top_y=court.net_top_y * sy,
                   net_posts=tuple((x*sx, y*sy) for x, y in court.net_posts),
                   player_zones=tuple(map(scale_rect, court.player_zones)),
                   ball_envelope=scale_rect(court.ball_envelope))


def _make_scenes(path, shots, plays, info, detect_scene_cuts):
    scenes = []
    table_ratios = [sum(p.court is not None for p in s.previews) / max(1, len(s.previews)) for s in shots]
    for number, (shot, motion, ratio) in enumerate(zip(shots, plays, table_ratios), 1):
        best = max(shot.previews, key=lambda p: p.quality, default=None)
        has_table = ratio >= .30
        active = [item for item in motion if item.keep_smart]
        if not best:
            kind = "intro" if number == 1 else "non_playing"
        elif detect_scene_cuts and shot.moving_samples >= max(3, .55 * len(shot.activity)):
            kind = "moving"
        elif detect_scene_cuts and active and _slow_cadence(path, FrameSpan(shot.start, shot.end), info.fps):
            kind = "replay"
        elif not has_table and not active and any(r >= .30 for r in table_ratios):
            kind = "closeup"
        else:
            kind = "playing"
        confidence = best.court.confidence if best and best.court else 0.
        stats = {"table_sample_ratio": ratio, "sample_count": len(shot.previews),
                 "active_sec": sum(item.end - item.start for item in active) / info.fps}
        if number > 1:
            stats["cut_type"] = "camera_cut" if kind == "playing" else kind
        scenes.append(SceneSegment(number, shot.start, shot.end, shot.start/info.fps, shot.end/info.fps,
                                   kind=kind, has_table=has_table, table_confidence=confidence,
                                   representative_frame=best.index if best else shot.start,
                                   court=_original_court(best.court, info) if best and has_table else None,
                                   stats=stats))
    primary = max((scene for scene in scenes if scene.kind == "playing"), default=None,
                  key=lambda s: (s.has_table, s.end_frame - s.start_frame, s.table_confidence))
    if primary is not None:
        primary.is_primary = True
        for scene in scenes:
            scene.identity_ambiguous = scene.kind == "playing" and scene is not primary
    return scenes


def _candidate_segments(scene, plays, weak_plays):
    # 疑似活动可能落入确认回合的留白，只报告仍处在回合外的部分。
    def gap(start, end):
        for play in weak_plays:
            left, right = max(start, play.start), min(end, play.end)
            if left < right:
                if start < left:
                    yield _Play(start, left, 0.), "idle"
                yield replace(play, start=left, end=right), "suspected"
                start = right
            if play.start >= end:
                break
        if start < end:
            yield _Play(start, end, 0.), "idle"

    start = scene.start_frame
    for play in plays:
        if start < play.start:
            yield from gap(start, play.start)
        yield play, "suspected" if play.short else "confirmed"
        start = play.end
    if start < scene.end_frame:
        yield from gap(start, scene.end_frame)


def _forced_parts(play, forced_spans):
    intervals = [(max(play.start, span.start_frame), min(play.end, span.end_frame))
                 for span in forced_spans if span.start_frame < play.end and play.start < span.end_frame]
    cursor = play.start
    for start, end in intervals:
        if cursor < start:
            yield cursor, start, False
        yield start, end, True
        cursor = end
    if cursor < play.end:
        yield cursor, play.end, False


def _make_rallies(shots, scenes, plays, config, fps):
    forced_spans = []
    for span in sorted(config.force_keep_spans or ()):
        if forced_spans and span.start_frame <= forced_spans[-1].end_frame:
            prior = forced_spans.pop()
            span = FrameSpan(prior.start_frame, max(prior.end_frame, span.end_frame))
        forced_spans.append(span)
    rallies, compact_frame = [], 0
    specified = None if config.selected_rallies is None else set(config.selected_rallies)
    base_id = 0
    for shot, scene, local_plays in zip(shots, scenes, plays):
        merged = _merge_plays(local_plays, shot, config, fps) if scene.kind == "playing" else []
        weak = [item for item in local_plays if not item.keep_smart] if scene.kind == "playing" else []
        for play, status in _candidate_segments(scene, merged, weak):
            base_id += 1
            # 显式编号引用初次扫描，再按原片帧坐标恢复其他片段。
            strength = play.keep_fast if config.skip_mode == "fast" else play.keep_smart
            auto = config.skip_mode == "off" or (scene.kind == "playing" and status != "idle" and strength)
            chosen = auto if specified is None else base_id in specified
            allowed = config.scene_mode != "primary_only" or scene.is_primary
            parts = (_forced_parts(play, forced_spans) if allowed and not chosen
                     else ((play.start, play.end, False),))
            for start, end, forced in parts:
                selected = allowed and (chosen or forced)
                reason = {"confirmed": "打球活动", "suspected": "疑似打球活动", "idle": "空闲"}[status]
                if status == "suspected" and play.keep_smart:
                    reason = "短发球或单拍"
                if scene.kind != "playing":
                    status_here, reason = scene.kind, scene.kind
                else:
                    status_here = status
                if forced:
                    reason = "强制保留"
                if chosen and not selected:
                    reason = "仅保留主机位"
                rally = RallySegment(len(rallies) + 1, scene.scene_id, start, end, start/fps, end/fps,
                                     status_here, selected, play.score, reason)
                if config.export_mode == "full":
                    rally.export_start_sec, rally.export_end_sec = rally.start_sec, rally.end_sec
                elif selected:
                    rally.export_start_sec = compact_frame / fps
                    compact_frame += end - start
                    rally.export_end_sec = compact_frame / fps
                rallies.append(rally)
    if specified and max(specified) > base_id:
        raise ValueError("指定的回合编号不在所选时间范围内")
    return rallies


def _recommended_frame(shots, scenes, plays, rallies, span, config, fps):
    if config.preview_sec is not None:
        return min(span.end_frame - 1, max(span.start_frame, round(config.preview_sec * fps)))
    depths = {scene.scene_id: (shot, motion) for scene, shot, motion in zip(scenes, shots, plays)}
    valid = [r for r in rallies if r.selected and r.status in ("confirmed", "suspected")]
    for rally in valid:
        shot, motion = depths[rally.scene_id]
        samples = [p for p in shot.previews if rally.start_frame <= p.index < rally.end_frame]
        active = [p for p in samples if any(item.keep_smart and item.start <= p.index < item.end
                                           for item in motion)]
        if active:
            return max(active, key=lambda p: p.quality).index
        if samples and rally.status == "confirmed":
            return max(samples, key=lambda p: p.quality).index
    selected_scenes = {r.scene_id for r in rallies if r.selected}
    for scene in scenes:
        if scene.kind == "playing" and scene.scene_id in selected_scenes:
            return scene.representative_frame
    for scene in scenes:
        if scene.kind == "playing":
            return scene.representative_frame
    return next((p.index for shot in shots for p in shot.previews), span.start_frame)


def scan_video_segments(video_path, clip_config=None, sample_fps=6.0, progress_callback=None):
    """扫描选区，返回覆盖整个半开帧区间的镜头和回合时间轴。"""
    config = clip_config if clip_config is not None else ClipConfig()
    if not 0 < sample_fps < math.inf:
        raise ValueError("采样帧率须为有限正数")
    info = probe_video(video_path)
    span = config.frame_span(info)
    if progress_callback is not None:
        progress_callback(ProgressUpdate(0.0, "粗扫阶段", "准备扫描视频帧", 0, len(span), 0.0, None))
    shots = _scan_shots(video_path, span, info, config, sample_fps, progress_callback)
    if progress_callback is not None:
        progress_callback(ProgressUpdate(15.0, "台网与球员锚点标定", "粗扫完成，开始标定", len(span), len(span),
                                         0.0, None))
    plays = [_find_plays(shot.activity, info.fps, config) for shot in shots]
    scenes = _make_scenes(video_path, shots, plays, info, config.detect_scene_cuts)
    if progress_callback is not None:
        progress_callback(ProgressUpdate(20.0, "台网与球员锚点标定", "场景与台网标定完成", len(span), len(span), 0.0, None))
    rallies = _make_rallies(shots, scenes, plays, config, info.fps)
    selected = sum(r.end_frame - r.start_frame for r in rallies if r.selected)
    warnings = []
    if not selected:
        warnings.append("选区内没有保留片段")
    if selected * 10 < len(span):
        warnings.append("选区跳过超过 90%，请核对回合或调整跳过设置")
    if any(s.kind == "playing" and not s.has_table for s in scenes):
        warnings.append("部分镜头台面识别置信度不足，已使用保守运动判断")
    preview = _recommended_frame(shots, scenes, plays, rallies, span, config, info.fps)
    result = VideoScanResult(info, scenes, rallies, preview, preview / info.fps,
                             selected / len(span), skipped_idle_seconds(rallies, info.fps),
                             warnings, str(video_path))
    if progress_callback is not None:
        progress_callback(ProgressUpdate(100.0, "报告与图表生成完成", "扫描完成", len(span), len(span), 0.0, 0.0))
    return result
