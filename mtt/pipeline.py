"""训练视频、参考视频与离线演示共用的分析流程。"""

import math
import copy
from bisect import bisect_right
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import fields, replace
from pathlib import Path
from statistics import mean
from time import perf_counter

from . import api_calibration, pose, taxonomy
from .api_stroke_classifier import refine_strokes
from .comparison import dtw_compare, generate_suggestions, load_builtin_template
from .metrics import compute_stroke_metrics
from .ball import TableConfig, estimate_spin, track_ball as detect_ball
from .court import detect_court
from .coach_api import coach_player
from .models import (AnalysisReport, BallDiagnostics, BallTrack, ClipConfig, ComparisonResult,
                     ComputeConfig, FrameSpan, Landmark, PlayerReport, PoseFrame, PoseSequence,
                     ProgressUpdate, RallySegment, SceneSegment, TimelineMap, VideoScanResult,
                     skipped_idle_seconds)
from .pose import refine_sequences, scheduled_analysis
from .smoothing import smooth_sequence
from .tracker import (PlayerTracker, TrackingIdentities, _geometry, fuse_keyframe_polygons,
                      keyframe_geometry_at,
                      merge_keyframe_player_anchors, parse_players, preview_players,
                      stable_sequences, translate_point, translate_polygon, translate_rect)
from .reporting import build_analysis_report, export_report
from .segmentation import SegmentationConfig, refine_impacts, segment_strokes
from .video import make_synthetic_video, probe_video, read_video, video_encoder, write_annotated_video


def _compare(stroke, metric, references, template):
    if references is not None:
        ref = next((m for m in references if m.label == metric.label), None)
        if ref is None:
            return None
        source = f"参考视频第 {ref.stroke_index + 1} 拍"
    else:
        label = metric.label if template == "auto" else template
        if label == "other":
            return None
        ref = load_builtin_template(label)
        source = "内置" + ref["name"]
    result = dtw_compare(metric, ref, impact_index=stroke.impact_frame - stroke.start_frame)
    if not result.alignment_path:
        return None
    result.reference = source
    generate_suggestions(metric, result)
    return result


def _summary(comparisons):
    valid = [c for c in comparisons if c]
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0]
    keys = sorted({k for c in valid for k in c.feature_distances})
    return ComparisonResult(
        reference=f"共对比 {len(valid)} 拍",
        distance=mean(c.distance for c in valid),
        normalized_distance=mean(c.normalized_distance for c in valid),
        feature_distances={k: mean(c.feature_distances[k] for c in valid if k in c.feature_distances)
                           for k in keys},
        suggestions=list(dict.fromkeys(s for c in valid for s in c.suggestions)),
    )


def _pose_scale(sequence):
    """以肩髋高度估计成像尺度，远台小幅挡球仍应通过位移门限。"""
    from statistics import median
    sizes = [abs(shoulder.y - hip.y) for frame in sequence.frames for side in ("left", "right")
             if (shoulder := frame.point(side + "_shoulder")) and (hip := frame.point(side + "_hip"))]
    return min(1., max(.33, median(sizes) / .24)) if sizes else 1.


def _segment(sequence, side="auto"):
    scale = _pose_scale(sequence)
    return segment_strokes(sequence, SegmentationConfig(
        side=side, min_speed=.35*scale, min_displacement=.035*scale))


def _measure(sequences, ball):
    return _measure_strokes(sequences, ball, {key: _segment(seq) for key, seq in sequences.items()})


def _measure_strokes(sequences, ball, strokes):
    if ball:
        swings = refine_impacts(sequences, strokes, ball)
        ball.spin, ball.spin_reason = estimate_spin(ball, next(iter(sequences.values())).fps, swings)
    metrics = {}
    for key, seq in sequences.items():
        metrics[key] = [compute_stroke_metrics(seq, s) for s in strokes[key]]
        for i, m in enumerate(metrics[key]):
            m.stroke_index = i
    return strokes, metrics


def _player_report(number, sequence, strokes, metrics, references, template):
    info = {"pose_frames": sum(bool(f.landmarks) for f in sequence.frames)}
    if not strokes:
        info["notice"] = ("未检测到人体，请检查画面与光照。" if not info["pose_frames"]
                          else "未检测到有效挥拍，请确保手腕可见且动作完整。")
    elif info["pose_frames"] < len(sequence.frames) * .5:
        info["notice"] = (f"仅 {info['pose_frames']}/{len(sequence.frames)} 帧检出人体，"
                          "分拍和指标可能不可靠，请对照原视频检查。")
    if references is not None and not references:
        info["reference_notice"] = "参考视频未检测到有效挥拍，本次跳过对比。"
    comparisons = [_compare(s, m, references, template) for s, m in zip(strokes, metrics)]
    return PlayerReport(number, sequence.fps, len(sequence.frames), strokes, metrics,
                        _summary(comparisons), comparisons, info)


def _finish(path, out_dir, sequences, info, config, target_players, ball, started,
            court, reference=None, ref_ball=None, *, measured=None, timeline=None,
            clip_summary=None, scenes=(), rallies=(), stage_timings=None, warnings=(),
            progress_callback=None, crop_rect=None):
    requested = parse_players(target_players)
    if requested and set(requested) - sequences.keys():
        raise ValueError(f"未检测到指定球员，可用编号为 {sorted(k for k in sequences if k)}")
    if requested:
        selected = {k: sequences[k] for k in requested}
    elif config.preview_ids:
        # A preview selection is an explicit identity lock.  Ignore the
        # tracker fallback slot 0 when the requested IDs are available.
        selected = {k: sequences[k] for k in config.preview_ids if k in sequences}
        selected = selected or sequences
    else:
        selected = sequences
    first = next(iter(selected.values()))
    info.update(compute_mode=config.mode, target_players=target_players)
    strokes, metrics = measured if measured is not None else _measure(selected, ball)
    if measured is None:
        first_impact = min((s.impact_frame for swings in strokes.values() for s in swings), default=None)
        for key, sequence in selected.items():
            taxonomy.classify_strokes(sequence, strokes[key], metrics[key], court=court, ball=ball,
                                      first_impact=first_impact)
    ref_metrics = {}
    if reference:
        _, ref_metrics = _measure(reference, ref_ball)
    players = []
    for key, seq in selected.items():
        refs = None
        if reference:
            ref_id = key if key in reference else next(iter(reference))
            refs = ref_metrics[ref_id]
        player = _player_report(key, seq, strokes[key], metrics[key], refs, info["template"])
        player.metadata["clothing_locked"] = key in info.get("locked_players", ())
        if reference and refs:
            frames = reference[ref_id].frames
            player.metadata["reference_player"] = ref_id
            if sum(bool(f.landmarks) for f in frames) < len(frames) * .5:
                player.metadata["reference_notice"] = "参考视频中检出人体的帧不足一半，请谨慎解读对比结果。"
        if progress_callback is not None and config.enable_api_coach and config.mode in ("api", "hybrid"):
            progress_callback(ProgressUpdate(84.0, "AI 教练深度点评", "正在请求云端生成教练点评…",
                                             0, 0, 0.0, None))
        coach_player(player, ball, config)
        players.append(player)
    main = players[0]
    report = build_analysis_report(path, first, main.strokes, main.metrics, main.comparison,
                                   metadata={**info, **main.metadata})
    report.comparisons = main.comparisons
    report.players = players if main.player_id else []
    report.ball = ball
    report.court = court
    if timeline is not None:
        report.clip_summary = clip_summary
        report.scenes = scenes
        report.rallies = rallies
        report.warnings = warnings
        report.stage_timings = stage_timings
    output = Path(out_dir)
    export_start = perf_counter()
    if timeline is None or timeline.frame_count or clip_summary["export_mode"] == "full":
        scope = (dict(timeline=timeline, export_mode=clip_summary["export_mode"], scenes=scenes,
                      rallies=rallies) if timeline is not None else {})
        export_callback = None
        if progress_callback is not None:
            def export_callback(update):
                # The video writer reports 0-100 within the export stage.
                emit_percent = 85.0 + 12.0 * min(100.0, max(0.0, update.percent)) / 100.0
                progress_callback(ProgressUpdate(
                    emit_percent, "标注视频导出编码", update.message,
                    update.current, update.total, update.fps, update.eta_sec))
        annotated = write_annotated_video(path, output / "annotated.mp4", first, main.strokes,
                                          sequences=selected, strokes_by_player=strokes, ball=ball,
                                          court=court, locked_players=info.get("locked_players", ()),
                                          use_pipeline=config.use_pipeline,
                                          encoder_preference=config.encoder_preference,
                                          progress_callback=export_callback, crop_rect=crop_rect,
                                          **scope)
        report.output_files["annotated_video"] = str(annotated)
        info["video_encoder"] = video_encoder(annotated) or "unknown"
        report.metadata["video_encoder"] = info["video_encoder"]
    elapsed = perf_counter() - started
    report.metadata.update(total_seconds=elapsed, total_fps=report.frame_count/elapsed)
    if stage_timings is not None:
        stage_timings.update(export=perf_counter() - export_start, total=elapsed)
    export_report(report, output)
    return report


def _ball_pass(path, sequences, court, table, config, info, factory, span, session, fallback,
               progress_callback=None, crop_rect=None):
    if (config.mode in ("gpu", "hybrid") and config.ball_device != "cpu"
            and "gpu_status" not in info and config.ball_backend != "motion_cpu"):
        info["gpu_status"] = session.status()
    first = next(iter(sequences.values()))

    def run(settings, create):
        detector = session.ball_detector(settings, info, create)
        if info["ball_device"] == "gpu":
            if settings.ball_device == "cpu" or settings.mode in ("cpu", "api"):
                raise ValueError("所选 CPU 模式不支持 GPU 球检测器")
            info["gpu_name"] = info.get("gpu_status", {}).get("gpu_name")
        elif settings.ball_device == "gpu":
            raise RuntimeError("GPU 球检测需要本地球权重或 GPU 检测器")
        return detect_ball(path, first, table, detector, court=court, players=sequences,
                           config=settings, info=info, frame_span=span,
                           progress_callback=progress_callback, crop_rect=crop_rect)

    if not fallback:
        try:
            return run(config, factory)
        except Exception as exc:
            auto = config.ball_backend == config.ball_device == "auto" and factory is None
            if config.mode != "hybrid" and not (config.mode == "gpu" and auto):
                raise
            if info["ball_backend"] == "motion_cpu":
                raise
            fallback.append(f"球检测器不可用，回退 CPU：{exc}")
    info["ball_fallback"] = fallback[0]
    if info["pose_device"] == "cpu":
        info["gpu_name"] = None
    return run(replace(config, ball_device="cpu", ball_backend="motion_cpu"), None)


@contextmanager
def _timed(timings, name):
    start = perf_counter()
    try:
        yield
    finally:
        timings[name] = timings.get(name, 0.) + perf_counter() - start


def _analyze_clip(path, config, backend, info, court, *, enable_reid, track_ball, table,
                  ball_detector_factory, session, span, context, timings, fallback,
                  pose_progress_callback=None, ball_progress_callback=None, **options):
    start = perf_counter()
    crop_rect = options.pop("crop_rect", None)
    with _timed(timings, "pose"):
        schedule_options = dict(court=court, enable_reid=enable_reid, frame_span=span,
                                session=session, tracking_context=context,
                                crop_rect=crop_rect, **options)
        if pose_progress_callback is not None:
            schedule_options["progress_callback"] = pose_progress_callback
        sequences, _ = scheduled_analysis(path, config, backend, info, **schedule_options)
    if (not context or context["identities"].anchor is None) and set(config.preview_ids) - sequences.keys():
        raise ValueError("首帧未检测到所选编号，请重新预览并选择球员")
    if config.refine_pose:
        with _timed(timings, "refine"):
            sequences = refine_sequences(path, sequences, frame_span=span,
                                         crop_rect=crop_rect)
    if config.smooth_landmarks:
        with _timed(timings, "smooth"):
            sequences = {k: smooth_sequence(s, beta=4 / _pose_scale(s)**2) for k, s in sequences.items()}
    ball = None
    if track_ball:
        with _timed(timings, "ball"):
            ball = _ball_pass(path, sequences, court, table, config, info, ball_detector_factory,
                              span, session, fallback, ball_progress_callback, crop_rect)
    info["analysis_seconds"] = perf_counter() - start
    return sequences, ball


def _scan(path, video, clip, span, cached, progress_callback=None):
    if (cached is not None and cached.video == video and cached.scenes and cached.rallies
            and (not cached.video_path or Path(cached.video_path).resolve() == Path(path).resolve())
            and all(items[0].start_frame <= span.start_frame and items[-1].end_frame >= span.end_frame
                    for items in (cached.scenes, cached.rallies))):
        return cached
    automatic = clip.selected_rallies is None and clip.scene_mode == "all_valid"
    short = len(span) / video.fps < clip.min_rally_sec
    direct = automatic and (clip.skip_mode == "off" or short)
    if direct and not short and clip.detect_scene_cuts:
        from .scene import possible_scene_change
        direct = not possible_scene_change(path, span)
    if direct:
        start, end = span.start_frame, span.end_frame
        seconds = start / video.fps, end / video.fps
        scene = SceneSegment(1, start, end, *seconds, representative_frame=start, is_primary=True)
        rally = RallySegment(1, 1, start, end, *seconds)
        return VideoScanResult(video, [scene], [rally])
    from .rally import scan_video_segments
    base = replace(clip, selected_rallies=None, force_keep_spans=None, scene_mode="all_valid")
    if progress_callback is None:
        return scan_video_segments(path, clip_config=base)
    return scan_video_segments(path, clip_config=base, progress_callback=progress_callback)


def _clip_plan(scan, clip, bounds):
    fps = scan.video.fps

    def bounded(item, **changes):
        start = max(item.start_frame, bounds.start_frame)
        end = min(item.end_frame, bounds.end_frame)
        if start < end:
            return replace(item, start_frame=start, end_frame=end, start_sec=start / fps,
                           end_sec=end / fps, **changes)

    scenes = [scene for item in scan.scenes
              if (scene := bounded(item, stats=dict(item.stats), identity_ambiguous=False)) is not None]
    rallies = [rally for item in scan.rallies
               if (rally := bounded(item, export_start_sec=None, export_end_sec=None)) is not None]
    by_scene = {scene.scene_id: scene for scene in scenes}
    selected = clip.selected_rallies
    if selected is not None and set(selected) - {r.rally_id for r in rallies}:
        raise ValueError("指定的回合编号不在所选时间范围内")
    segments = []
    for rally in rallies:
        scene = by_scene[rally.scene_id]
        keep = (clip.skip_mode == "off" or rally.selected) if selected is None else rally.rally_id in selected
        auto_selected = rally.selected
        forced = clip.force_keep_spans or ()
        if keep and clip.skip_mode != "off" and selected is None and rally.kept_spans:
            forced = (*forced, *rally.kept_spans)
            keep_whole = False
        else:
            keep_whole = keep
        if clip.scene_mode == "primary_only" and not scene.is_primary:
            ranges = []
            rally.reason = "仅保留主机位"
        elif keep_whole:
            ranges = [(rally.start_frame, rally.end_frame)]
        else:
            ranges = sorted((max(rally.start_frame, span.start_frame), min(rally.end_frame, span.end_frame))
                            for span in forced
                            if span.start_frame < rally.end_frame and span.end_frame > rally.start_frame)
        merged = []
        for start, end in ranges:
            if merged and start <= merged[-1][1]:
                merged[-1] = merged[-1][0], max(end, merged[-1][1])
            else:
                merged.append((start, end))
        rally.selected = bool(merged)
        if rally.selected and not keep:
            rally.reason = "强制保留"
        elif selected is not None and rally.selected != auto_selected and rally.reason != "仅保留主机位":
            rally.reason = "手动恢复" if rally.selected else "手动取消"
        spans = [FrameSpan(start, end) for start, end in merged]
        rally.kept_spans = spans
        segments.extend((span, rally, scene) for span in spans)
    timeline = TimelineMap([span for span, _, _ in segments], fps)
    for index, (_, rally, _) in enumerate(segments):
        if rally.export_start_sec is None:
            rally.export_start_sec = timeline.offsets[index] / fps
        rally.export_end_sec = timeline.offsets[index + 1] / fps
    if clip.export_mode == "full":
        for rally in rallies:
            rally.export_start_sec, rally.export_end_sec = rally.start_sec, rally.end_sec
    if clip.skip_mode == "off" and selected is None:
        continuous = []
        for span, rally, scene in segments:
            if continuous and continuous[-1][2] is scene and continuous[-1][0].end_frame == span.start_frame:
                previous, first_rally, _ = continuous.pop()
                continuous.append((FrameSpan(previous.start_frame, span.end_frame), first_rally, scene))
            else:
                continuous.append((span, rally, scene))
        segments = continuous
        timeline = TimelineMap([span for span, _, _ in segments], fps)
    return scenes, rallies, segments, timeline


def _is_realtime(scene):
    return scene.kind == "playing"


def _keyframes_for_scene(keyframes, scene, total_scenes=1):
    """返回属于该机位的标定帧；优先按真实帧号区间归属，单机位兜底兼容。"""
    matched = []
    for item in (keyframes or []):
        f_idx = getattr(item, "frame_index", None)
        if isinstance(f_idx, int) and scene.start_frame <= f_idx <= scene.end_frame:
            matched.append(item)
        elif total_scenes == 1 and getattr(item, "scene_id", None) in (None, scene.scene_id):
            matched.append(item)
        elif f_idx is None and getattr(item, "scene_id", None) in (None, scene.scene_id):
            matched.append(item)
    return matched


def fuse_calibration_keyframes(keyframes, *, scene_id=None, moving=False):
    """公开的多帧台网融合入口，供 Web 和批处理复用。"""
    return fuse_keyframe_polygons(keyframes, scene_id=scene_id, moving=moving)


def _apply_keyframe_geometry(court, keyframes, scene, frame_index=None, crop_rect=None):
    if court is None or not keyframes:
        return court
    import numpy as np
    from .court import _ball_envelope, _bounds, _player_zones

    if scene.kind == "moving" and frame_index is not None:
        fused = keyframe_geometry_at(keyframes, frame_index, scene_id=scene.scene_id)
    else:
        fused = fuse_keyframe_polygons(keyframes, scene_id=scene.scene_id,
                                       moving=scene.kind == "moving")
    if isinstance(fused, list):
        fused = fused[0] if fused else {}
    if not fused:
        return court
    if crop_rect is not None:
        cx1, cy1, cx2, cy2 = crop_rect
        crop_w, crop_h = int(cx2 - cx1), int(cy2 - cy1)
        if court.width == crop_w and court.height == crop_h:
            fused = {
                name: (translate_polygon(value, crop_rect, crop_w, crop_h)
                       if name in ("table_polygon", "net_polygon") and value else value)
                for name, value in fused.items()
            }
    result = copy.copy(court)
    for name in ("table_polygon", "net_polygon"):
        value = fused.get(name)
        if value:
            try:
                setattr(result, name, tuple(value))
            except (AttributeError, TypeError):
                pass
    polygon = fused.get("table_polygon")
    net = fused.get("net_polygon")
    if (polygon or net) and any(getattr(k, "source", "") == "manual" for k in keyframes):
        result.source = "manual"
        result.confidence = max(float(result.confidence), 0.95)
    if polygon:
        quad = np.asarray(polygon, dtype=np.float32)
        box = _bounds(quad)
        result.table_bbox = tuple(map(float, box))
        result.table_y = float(quad[:, 1].mean())
        result.orientation = ("side" if np.linalg.norm(quad[1] - quad[0])
                              >= np.linalg.norm(quad[3] - quad[0]) else "end")
    if net:
        result.net_posts = (tuple(map(float, net[0])), tuple(map(float, net[1])))
        result.net_x = sum(point[0] for point in net[:2]) / 2
        result.net_top_y = sum(point[1] for point in net[:2]) / 2
        result.table_y = sum(point[1] for point in net[2:]) / 2
    if polygon and result.width and result.height:
        quad = np.asarray(result.table_polygon, dtype=np.float32)
        box = _bounds(quad)
        w, h = result.width, result.height
        zones = _player_zones(quad, result.orientation, w, h)
        envelope = _ball_envelope(box, result.orientation, w, h, result.net_top_y, [], result.confidence)
        result.player_zones = tuple(tuple(map(float, np.clip(z, 0, (w, h, w, h)))) for z in zones)
        result.ball_envelope = tuple(map(float, np.clip(envelope, 0, (w, h, w, h))))
    return result


def apply_crop_to_court(court, crop_rect):
    """将原片标定几何转换到裁剪后局部画布，已裁剪对象幂等返回。"""
    if court is None or crop_rect is None:
        return court
    cx1, cy1, cx2, cy2 = crop_rect
    width, height = int(cx2 - cx1), int(cy2 - cy1)
    if court.width == width and court.height == height:
        return court
    result = copy.copy(court)
    result.width, result.height = width, height
    for name in ("table_polygon", "net_polygon"):
        points = getattr(result, name, ()) or ()
        if points:
            setattr(result, name, tuple(translate_polygon(points, crop_rect,
                                                         result.width, result.height)))
    for name in ("table_bbox", "ball_envelope"):
        value = translate_rect(getattr(result, name, None), crop_rect, result.width, result.height)
        setattr(result, name, value)
    for name in ("net_posts",):
        points = getattr(result, name, ()) or ()
        if points:
            setattr(result, name, tuple(translate_polygon(points, crop_rect,
                                                         result.width, result.height)))
    for name in ("net_x",):
        value = getattr(result, name, None)
        if value is not None:
            setattr(result, name, float(value - cx1))
    for name in ("table_y", "net_top_y"):
        value = getattr(result, name, None)
        if value is not None:
            setattr(result, name, float(value - cy1))
    zones = []
    for zone in getattr(result, "player_zones", ()) or ():
        value = translate_rect(zone, crop_rect, result.width, result.height)
        if value:
            zones.append(value)
    result.player_zones = tuple(zones)
    return result


def apply_crop_to_anchor(anchor, crop_rect, *, _memo=None):
    """将原片 PreviewAnchor 转换为裁剪画布坐标，已裁剪锚点幂等保持并支持按 id() 记忆化。"""
    if anchor is None or crop_rect is None or getattr(anchor, "court", None) is None:
        return anchor
    if _memo is not None and id(anchor) in _memo:
        return _memo[id(anchor)]
    cx1, cy1, cx2, cy2 = crop_rect
    width, height = int(cx2 - cx1), int(cy2 - cy1)
    if anchor.court.width == width and anchor.court.height == height:
        if _memo is not None:
            _memo[id(anchor)] = anchor
        return anchor
    result = copy.copy(anchor)
    result.court = apply_crop_to_court(anchor.court, crop_rect)
    image = getattr(anchor, "image", None)
    if image is not None:
        try:
            result.image = image[cy1:cy2, cx1:cx2].copy()
        except (AttributeError, IndexError, TypeError):
            result.image = image
    boxes, centers, valid = {}, {}, set()
    for number in anchor.ids:
        rect = translate_rect(anchor.boxes.get(number), crop_rect, width, height)
        center = anchor.centers.get(number)
        if rect is None or center is None:
            continue
        local_center = translate_point(center, crop_rect)
        if not (0.0 <= local_center[0] <= width and 0.0 <= local_center[1] <= height):
            continue
        boxes[number] = rect
        centers[number] = local_center
        valid.add(number)
    result.ids = [number for number in anchor.ids if number in valid]
    result.boxes = boxes
    result.centers = centers
    result.clothing = {number: profile for number, profile in anchor.clothing.items() if number in valid}
    result.positions = {number: side for number, side in anchor.positions.items() if number in valid}
    result.handedness = {number: side for number, side in anchor.handedness.items() if number in valid}
    if _memo is not None:
        _memo[id(anchor)] = result
    return result


def _apply_crop_to_player_anchor_data(data, crop_rect):
    if crop_rect is None:
        return data
    cx1, cy1, cx2, cy2 = crop_rect
    width, height = int(cx2 - cx1), int(cy2 - cy1)
    raw_boxes = data.get("boxes", {})
    boxes, centers, valid = {}, {}, set()
    for number, rect in raw_boxes.items():
        cropped = translate_rect(rect, crop_rect, width, height)
        center = data.get("centers", {}).get(number)
        if cropped is None or center is None:
            continue
        local_center = translate_point(center, crop_rect)
        if not (0.0 <= local_center[0] <= width and 0.0 <= local_center[1] <= height):
            continue
        boxes[number] = cropped
        centers[number] = local_center
        valid.add(number)
    return {
        **data,
        "boxes": boxes,
        "centers": centers,
        "handedness": {number: side for number, side in data.get("handedness", {}).items()
                       if number in valid},
        "clothing": {number: profile for number, profile in data.get("clothing", {}).items()
                     if number in valid or number not in raw_boxes},
    }


def _apply_crop_to_table(table, crop_rect):
    if table is None or crop_rect is None:
        return table
    cx1, cy1, _, _ = crop_rect
    values = vars(table).copy()
    if values.get("net_x") is not None:
        values["net_x"] -= cx1
    if values.get("net_top_y") is not None:
        values["net_top_y"] -= crop_rect[1]
    if values.get("table_y") is not None:
        values["table_y"] -= crop_rect[1]
    return TableConfig(**values)


def _nearest_span(spans, frame):
    return min(spans, key=lambda span: max(0, span.start_frame - frame, frame - span.end_frame + 1))


def _scene_calibration(path, scene, config, span, frame, prior_anchor, table, roi, scope, warnings,
                       progress_callback=None, table_polygon=None, net_polygon=None):
    prior_court = prior_anchor.court if prior_anchor is not None else scene.court
    manual_input = (roi is not None or table_polygon is not None or net_polygon is not None
                    or (table is not None and any(v is not None for v in vars(table).values())))
    manual = manual_input or (prior_court is not None and prior_court.source == "manual")
    anchor = prior_anchor
    if prior_anchor is not None and prior_court.source == "api_vision":
        scene.stats["api_calibration"] = "preview"
        if not manual:
            return prior_court, anchor, config
    elif not manual and config.enable_api_calibration and span is not None and _is_realtime(scene):
        anchor_frame = min(span.end_frame - 1, max(span.start_frame, frame))
        if progress_callback is not None:
            progress_callback(ProgressUpdate(
                14.0, "API 视觉标定台网与球员",
                f"正在请求云端模型标定机位 {scene.scene_id} 关键帧…", 0, 0, 0.0, None))
        result, reason, unsupported = None, "标定接口不可用", not config.api.supports_vision
        if unsupported:
            reason = "当前 API 模型不支持图像输入"
        else:
            try:
                result = api_calibration.calibrate_scene(
                    path, span, config, scene_id=scene.scene_id, anchor_frame=anchor_frame)
                unsupported = result.vision_unsupported
                reason = result.reason or reason
            except api_calibration.VisionUnsupported:
                unsupported, reason = True, "当前 API 模型不支持图像输入"
            except api_calibration.ApiError:
                pass
        if unsupported and config.api.supports_vision:
            config = replace(config, api_provider=replace(config.api, vision_capable=False))
        if result is not None and result.court is not None:
            anchor = result.anchor or prior_anchor
            scene.stats["api_calibration"] = "api_vision"
            if not manual:
                return result.court, anchor, config
        else:
            warnings.append(f"机位 {scene.scene_id} 的 API 标定未完成（{reason}），使用本地标定。")
            scene.stats["api_calibration"] = "local"
    if prior_court is not None and prior_court.source == "manual" and not manual_input:
        return prior_court, anchor, config
    calibrated = detect_court(path, table=table, court_roi=roi,
                              table_polygon=table_polygon, net_polygon=net_polygon, **scope)
    if (not manual and prior_court is not None and calibrated.source == "fallback"
            and prior_court.confidence > calibrated.confidence):
        return prior_court, anchor, config
    return calibrated, anchor, config


def _scene_hands(anchor, tracking_anchor, indexed_spans, local_results, fps):
    if anchor is None:
        return {}
    hands = {number: side for number, side in anchor.handedness.items() if side in ("left", "right")}
    if not hands:
        return {}
    if anchor is tracking_anchor:
        return hands
    if not anchor.centers or not (anchor.court.width and anchor.court.height):
        return {}
    centers = {}
    for index, span in indexed_spans:
        local = anchor.frame_index - span.start_frame
        for number, sequence in local_results[index][0].items():
            if not number:
                continue
            start = max(0, local - round(.5 * fps))
            stop = min(len(sequence.frames), local + round(.5 * fps) + 1)
            for i in range(start, stop):
                if (geometry := _geometry(sequence.frames[i], anchor.court)) is not None:
                    gap = abs(local - i)
                    if number not in centers or gap < centers[number][0]:
                        centers[number] = gap, geometry[0]
    choices = []
    for number, (_, (x, y)) in centers.items():
        for candidate, (u, v) in anchor.centers.items():
            distance = math.hypot(x - u / anchor.court.width, y - v / anchor.court.height)
            choices.append((distance, number, candidate))
    matched = {}
    for distance, number, candidate in choices:
        if (candidate in hands and distance <= .16
                and all(other >= distance + .04 for other, player, hint in choices
                        if (player == number) != (hint == candidate))):
            matched[number] = hands[candidate]
    return matched


def _classify_segments(segments, results, rallies, first_impacts):
    starts = [rally.start_frame for rally in rallies]
    for index, (span, _, scene) in enumerate(segments):
        players, ball, strokes, metrics = results[index]
        for number, swings in strokes.items():
            groups = defaultdict(list)
            for stroke, metric in zip(swings, metrics[number]):
                rally = bisect_right(starts, span.start_frame + stroke.impact_frame) - 1
                groups[rally].append((stroke, metric))
            for rally, pairs in groups.items():
                local_strokes, local_metrics = map(list, zip(*pairs))
                taxonomy.classify_strokes(
                    players[number], local_strokes, local_metrics, court=scene.court, ball=ball,
                    first_impact=first_impacts[rally] - span.start_frame)
                for stroke, metric in pairs:
                    stroke.technique_features.update(
                        elbow_angle_start=metric.elbow_angle_start,
                        elbow_angle_impact=metric.elbow_angle_impact,
                        elbow_angle_range=metric.elbow_angle_range)


def _merge_ball(results):
    if not results:
        return None
    calibration = next((ball.calibration for _, ball, realtime in results
                        if realtime and ball.speed_m_s is not None), results[0][1].calibration)
    summary = BallTrack(calibration=dict(calibration))
    speeds_px, speeds_m, spins = [], [], []
    for span, ball, realtime in results:
        offset = span.start_frame
        summary.points.extend(replace(p, frame_index=p.frame_index + offset,
                                      speed_px_s=p.speed_px_s if realtime else None) for p in ball.points)
        summary.crossings.extend(dict(event, frame=event["frame"] + offset) for event in ball.crossings)
        summary.bounces.extend(i + offset for i in ball.bounces)
        summary.turns.extend(i + offset for i in ball.turns)
        summary.contacts.update({i + offset: number for i, number in ball.contacts.items()})
        for field in fields(BallDiagnostics):
            name = field.name
            setattr(summary.diagnostics, name, getattr(summary.diagnostics, name) + getattr(ball.diagnostics, name))
        if realtime:
            weight = max(1, sum(p.speed_px_s is not None for p in ball.points))
            for entries, speed in ((speeds_px, ball.speed_px_s), (speeds_m, ball.speed_m_s)):
                if speed is not None:
                    entries.append((speed, weight))
            if ball.spin != "unknown":
                spins.append((ball.spin, ball.spin_reason))
    if speeds_px and speeds_m:
        summary.speed_px_s = sum(v * n for v, n in speeds_px) / sum(n for _, n in speeds_px)
        summary.speed_m_s = sum(v * n for v, n in speeds_m) / sum(n for _, n in speeds_m)
    if len({spin for spin, _ in spins}) == 1:
        summary.spin, summary.spin_reason = spins[0]
    elif spins:
        summary.spin_reason = "各分析段的旋转趋势不同"
    elif len(results) == 1 and results[0][2]:
        summary.spin_reason = results[0][1].spin_reason
    return summary


def _combine_segments(video, segments, results, scenes, rallies):
    sequences, strokes, metrics = {}, {}, {}
    numbers = sorted({key for sequences, _, _, _ in results.values() for key in sequences if key}) or [0]
    for number in numbers:
        sequences[number] = PoseSequence([], video.fps, video.width, video.height)
        strokes[number], metrics[number] = [], []
    ball_results = []
    scene_balls = {scene.scene_id: [] for scene in scenes}
    rally_starts = [rally.start_frame for rally in rallies]
    scene_ids = {scene.scene_id: scene for scene in scenes}
    for rally in rallies:
        if rally.selected:
            scene_ids[rally.scene_id].stats["rally_ids"].append(rally.rally_id)
    for index, (span, _, scene) in enumerate(segments):
        players, ball, local_strokes, local_metrics = results[index]
        offset = span.start_frame
        scene.stats["frame_count"] += len(span)
        realtime = _is_realtime(scene)
        if ball is not None:
            entry = span, ball, realtime
            ball_results.append(entry)
            scene_balls[scene.scene_id].append(entry)
        for number, sequence in sequences.items():
            local = players.get(number)
            if local is None:
                sequence.frames.extend(PoseFrame(i, i / video.fps, [], video.width, video.height)
                                       for i in range(span.start_frame, span.end_frame))
                continue
            if len(local.frames) != len(span):
                raise RuntimeError("片段帧数与姿态序列不一致")
            sequence.frames.extend(replace(frame, frame_index=i, timestamp=i / video.fps)
                                   for i, frame in enumerate(local.frames, offset))
            if not number:
                continue
            counts = scene.stats["players"].setdefault(number, {"pose_frames": 0, "stroke_count": 0})
            counts["pose_frames"] += sum(bool(frame.landmarks) for frame in local.frames)
            counts["stroke_count"] += len(local_strokes.get(number, ()))
            for stroke, metric in zip(local_strokes.get(number, ()), local_metrics.get(number, ())):
                impact = stroke.impact_frame + offset
                rally_index = bisect_right(rally_starts, impact) - 1
                strokes[number].append(replace(
                    stroke, start_frame=stroke.start_frame + offset, end_frame=stroke.end_frame + offset,
                    impact_frame=impact, raw_impact_frame=stroke.raw_impact_frame + offset,
                    phases={name: (a + offset, b + offset) for name, (a, b) in stroke.phases.items()},
                    scene_id=scene.scene_id, rally_id=rallies[rally_index].rally_id))
                if not realtime:
                    metric.wrist_peak_speed = None
                    metric.feature_series = {k: v for k, v in metric.feature_series.items() if k != "wrist_speed"}
                metrics[number].append(replace(metric, stroke_index=len(metrics[number])))
    for scene in scenes:
        scene.stats["stroke_count"] = sum(p["stroke_count"] for p in scene.stats["players"].values())
        ball = _merge_ball(scene_balls[scene.scene_id])
        if ball is not None:
            scene.stats.update(speed_px_s=ball.speed_px_s, speed_m_s=ball.speed_m_s, spin=ball.spin,
                               ball_detected_frames=ball.diagnostics.detected_frames,
                               calibration=ball.calibration)
    return sequences, _merge_ball(ball_results), (strokes, metrics)


def analyze_video(video_path, out_dir, reference_video=None, backend="mediapipe",
                  template="auto", *, compute_config=None, target_players="all",
                  enable_reid=False, track_ball=True, table=None, ball_detector_factory=None,
                  clip_config=None, scan_result=None, preview_anchor=None,
                  calibration_keyframes=None, table_polygon=None, net_polygon=None,
                  progress_callback=None, **pose_options) -> AnalysisReport:
    from .court import validate_polygon

    table_polygon = validate_polygon(table_polygon, "球台") if table_polygon else None
    net_polygon = validate_polygon(net_polygon, "球网") if net_polygon else None
    if template not in ("auto", "forehand", "backhand"):
        raise ValueError("模板仅支持 auto、forehand 或 backhand")
    if reference_video is not None and template != "auto":
        raise ValueError("请在参考视频和指定模板中任选一个")
    target = (Path(out_dir) / "annotated.mp4").resolve()
    if any(target == Path(p).resolve() for p in (video_path, reference_video) if p is not None):
        raise ValueError("请换一个输出目录，以免覆盖原视频")
    requested = parse_players(target_players)
    config = compute_config or ComputeConfig()
    last_percent = -1.0
    def emit(update):
        nonlocal last_percent
        if progress_callback is not None:
            percent = min(100.0, max(last_percent, float(update.percent)))
            last_percent = percent
            progress_callback(ProgressUpdate(percent, update.stage, update.message,
                                             update.current, update.total, update.fps, update.eta_sec))

    emit(ProgressUpdate(0.0, "准备分析", "开始分析视频", 0, 0, 0.0, None))
    legacy_selection = clip_config is None and scan_result is None and preview_anchor is None
    clip = clip_config or ClipConfig(skip_mode="smart" if scan_result is not None else "off")
    calibration_keyframes = list(calibration_keyframes or ())
    crop_rect = getattr(clip, "crop_rect", None)
    info = dict(template=template, enable_reid=enable_reid, smooth_landmarks=config.smooth_landmarks,
                refine_pose=config.refine_pose, preview_ids=config.preview_ids, max_players=config.max_players,
                pose_device="off", backend=backend, ball_device="off", ball_backend="off",
                gpu_name=None, pipeline_active=config.use_pipeline)
    started = perf_counter()
    timings = dict.fromkeys(("scan", "court", "preview", "pose", "refine", "smooth", "ball", "metrics"), 0.)
    with _timed(timings, "scan"):
        video = probe_video(video_path)
        if crop_rect is not None:
            from .models import normalize_crop_rect
            crop_rect = normalize_crop_rect(crop_rect, video.width, video.height)
            if crop_rect != getattr(clip, "crop_rect", None):
                clip = replace(clip, crop_rect=crop_rect)
        info["crop_rect"] = crop_rect
        bounds = clip.frame_span(video)
        scan_callback = None
        if progress_callback is not None:
            def scan_callback(update):
                emit(ProgressUpdate(12.0 * min(100.0, max(0.0, update.percent)) / 100.0,
                                    "粗扫机位与回合", update.message, update.current,
                                    update.total, update.fps, update.eta_sec))
        scan = _scan(video_path, video, clip, bounds, scan_result, scan_callback)
        scenes, rallies, segments, timeline = _clip_plan(scan, clip, bounds)
    emit(ProgressUpdate(12.0, "粗扫机位与回合", "扫描与剪辑规划完成", 0, 0, 0.0, None))
    warnings = list(scan.warnings)
    if not segments:
        warnings.append("所选范围内没有保留的回合")
    fps = video.fps
    analysis_video = (replace(video, width=int(crop_rect[2] - crop_rect[0]),
                              height=int(crop_rect[3] - crop_rect[1]))
                      if crop_rect is not None else video)
    primary = next((s for s in scenes if s.is_primary), scenes[0] if scenes else None)
    anchor_scene = None
    anchor_frame = (preview_anchor.frame_index if preview_anchor is not None
                    else int(clip.preview_sec * fps + 1e-9) if clip.preview_sec is not None else None)
    if anchor_frame is not None:
        anchor_scene = next((s for s in scenes if s.start_frame <= anchor_frame < s.end_frame), None)
        if anchor_scene is None:
            raise ValueError("预览锚点不在所选时间范围内")
        if preview_anchor is not None and preview_anchor.scene_id != anchor_scene.scene_id:
            raise ValueError("预览锚点所在机位已变化，请重新预览")
    calibration_scene = anchor_scene or primary
    spans_by_scene = defaultdict(list)
    for index, (span, _, scene) in enumerate(segments):
        spans_by_scene[scene.scene_id].append((index, span))
    caller_preview_anchor = preview_anchor is not None
    explicit_keyframe_boxes = any(bool(getattr(item, "player_boxes", None))
                                  for item in calibration_keyframes)
    scene_anchors = {}
    keyframe_data_by_scene = {}
    keyframe_hands_by_scene = {}
    anchor_crop_memo = {}
    for scene in scenes:
        scene_keyframes = _keyframes_for_scene(calibration_keyframes, scene, len(scenes))
        merged_scene = _apply_crop_to_player_anchor_data(
            merge_keyframe_player_anchors(scene_keyframes), crop_rect)
        keyframe_data_by_scene[scene.scene_id] = merged_scene
        keyframe_hands_by_scene[scene.scene_id] = merged_scene["handedness"]
        scene.stats.update(frame_count=0, players={}, rally_ids=[], realtime_speed=_is_realtime(scene))
        indexed_spans = spans_by_scene.get(scene.scene_id, ())
        if not indexed_spans and scene is not anchor_scene:
            continue
        manual_roi = config.court_roi if scene is calibration_scene else None
        scene_table = table if scene is calibration_scene else None
        scene_table_poly = table_polygon if scene is calibration_scene else None
        scene_net_poly = net_polygon if scene is calibration_scene else None
        frame = (anchor_frame if scene is anchor_scene else
                 min(scene.end_frame - 1, max(scene.start_frame, scene.representative_frame)))
        scope = {} if legacy_selection and len(scenes) == 1 else dict(
            frame_span=FrameSpan(scene.start_frame, scene.end_frame), anchor_frame=frame)
        kept = _nearest_span((span for _, span in indexed_spans), frame) if indexed_spans else None
        with _timed(timings, "court"):
            raw_court, raw_anchor, config = _scene_calibration(
                video_path, scene, config, kept, frame, preview_anchor if scene is anchor_scene else None,
                scene_table, manual_roi, scope, warnings, progress_callback=emit,
                table_polygon=scene_table_poly, net_polygon=scene_net_poly)
            scene.court = _apply_keyframe_geometry(
                raw_court, scene_keyframes, scene, frame, crop_rect=crop_rect)
            scene.court = apply_crop_to_court(scene.court, crop_rect)
            scene_anchors[scene.scene_id] = apply_crop_to_anchor(
                raw_anchor, crop_rect, _memo=anchor_crop_memo)
            scene.has_table = scene.court.source != "fallback" and scene.court.table_bbox is not None
            scene.table_confidence = scene.court.confidence
    if preview_anchor is not None:
        preview_anchor = apply_crop_to_anchor(preview_anchor, crop_rect, _memo=anchor_crop_memo)
    emit(ProgressUpdate(18.0, "台网与球员锚点标定", "台网与球员锚点标定完成", 0, 0, 0.0, None))

    fallback, local_results, segment_info = [], {}, {}
    reference = ref_ball = None
    with pose.InferenceSession() as session:
        if anchor_scene is not None and not config.preview_ids:
            candidate = scene_anchors.get(anchor_scene.scene_id)
            if candidate is not None and candidate.ids and candidate.court.source == "api_vision":
                preview_anchor = candidate
        if anchor_scene is not None and preview_anchor is None:
            api_anchor = scene_anchors.get(anchor_scene.scene_id)
            if (api_anchor is not None and api_anchor.frame_index == anchor_frame and api_anchor.ids
                    and set(config.preview_ids) <= set(api_anchor.ids)):
                preview_anchor = api_anchor
            else:
                preview_options = {k: v for k, v in pose_options.items() if k != "face_hook"}
                with _timed(timings, "preview"):
                    preview_anchor = preview_players(
                        video_path, anchor_frame, scene_id=anchor_scene.scene_id,
                        frame_span=FrameSpan(anchor_scene.start_frame, anchor_scene.end_frame),
                        config=config, table=_apply_crop_to_table(table, crop_rect),
                        backend=backend, court=anchor_scene.court,
                        session=session, crop_rect=crop_rect, **preview_options)
        if preview_anchor is not None and set(config.preview_ids) - set(preview_anchor.ids):
            if calibration_keyframes:
                config = replace(config, preview_ids=tuple(i for i in config.preview_ids if i in preview_anchor.ids))
            else:
                raise ValueError("锚点没有所选球员编号，请重新预览并选择球员")
        tracking_anchor = preview_anchor if preview_anchor is not None and preview_anchor.ids else None
        if tracking_anchor is None and preview_anchor is None and not config.preview_ids:
            tracking_anchor = next((scene_anchors[s.scene_id] for s in scenes
                                    if scene_anchors.get(s.scene_id) is not None
                                    and scene_anchors[s.scene_id].ids), None)
        identities = (TrackingIdentities(tracking_anchor, config.preview_ids)
                      if tracking_anchor is not None or len(segments) > 1 else None)
        if calibration_keyframes:
            if identities is None:
                identities = TrackingIdentities(tracking_anchor, config.preview_ids)
            selected_ids = sorted({int(number) for item in calibration_keyframes
                                   for number in (getattr(item, "selected_player_ids", ()) or ())})
            merged = _apply_crop_to_player_anchor_data(
                merge_keyframe_player_anchors(calibration_keyframes), crop_rect)
            valid_ids = set(merged["centers"])
            if explicit_keyframe_boxes and not caller_preview_anchor and valid_ids:
                identities.anchor = None
                identities.templates.clear()
                identities.positions.clear()
            for number, profile in merged["clothing"].items():
                if crop_rect is not None and explicit_keyframe_boxes and number not in valid_ids:
                    continue
                if hasattr(profile, "upper"):
                    identities.templates[number] = (profile.upper, profile.lower)
            for number in valid_ids:
                identities.templates.setdefault(number, (None, None))
            if crop_rect is not None and explicit_keyframe_boxes:
                selected_ids = [number for number in selected_ids if number in valid_ids]
                identities.selected = tuple(number for number in identities.selected if number in valid_ids)
            for scene in scenes:
                data = keyframe_data_by_scene.get(scene.scene_id, {})
                centers_map = data.get("centers") or merged["centers"]
                if scene.court is not None and scene.court.width and scene.court.height:
                    for number, center in centers_map.items():
                        identities.positions[scene.scene_id, number] = (
                            float(center[0] / scene.court.width), float(center[1] / scene.court.height))
            if selected_ids and not identities.selected:
                identities.selected = tuple(selected_ids)
            identities.next_id = max([identities.next_id, *identities.templates.keys(),
                                      *identities.selected], default=0) + 1
        order = list(range(len(segments)))
        if tracking_anchor is not None:
            tracked_frame = tracking_anchor.frame_index
            order.sort(key=lambda i: (segments[i][2].scene_id != tracking_anchor.scene_id,
                                      max(0, segments[i][0].start_frame - tracked_frame,
                                          tracked_frame - segments[i][0].end_frame + 1)))
        elif not config.preview_ids:
            order.sort(key=lambda i: not _is_realtime(segments[i][2]))
        options = dict(enable_reid=enable_reid, track_ball=track_ball, session=session,
                       ball_detector_factory=ball_detector_factory, timings=timings, fallback=fallback, **pose_options)
        pose_total = sum(len(item[0]) for item in segments)
        pose_done = 0
        for ordinal, index in enumerate(order):
            span, _, scene = segments[index]
            segment_config = config if ordinal == 0 and preview_anchor is None else replace(config, preview_ids=())
            context = (dict(identities=identities, scene_id=scene.scene_id, frame_offset=span.start_frame)
                       if identities is not None else None)
            if (context and scene_anchors.get(scene.scene_id) is not None
                    and not (explicit_keyframe_boxes and not caller_preview_anchor)):
                context["scene_anchor"] = scene_anchors[scene.scene_id]
            current = segment_info[index] = {}
            decode_span = None if span.start_frame == 0 and span.end_frame == video.frame_count else span
            def clip_pose_progress(update, base=pose_done):
                if progress_callback is None:
                    return
                local_total = update.total or len(span)
                local_current = min(local_total, max(0, update.current))
                current = min(pose_total, base + local_current)
                ratio = current / pose_total if pose_total else 1.0
                pose_end = 72.0 if not track_ball else 46.0
                percent = 18.0 + (pose_end - 18.0) * ratio
                fps_value = update.fps
                eta = update.eta_sec
                if pose_total and fps_value > 0:
                    eta = (pose_total - current) / fps_value
                emit(ProgressUpdate(min(pose_end, max(18.0, percent)),
                                    "GPU/CPU 姿态估计", update.message,
                                    current, pose_total, fps_value, eta))
            def clip_ball_progress(update, base=pose_done):
                if progress_callback is None:
                    return
                local_total = update.total or len(span)
                local_current = min(local_total, max(0, update.current))
                current = min(pose_total, base + local_current)
                ratio = current / pose_total if pose_total else 1.0
                fps_value = update.fps
                eta = update.eta_sec
                if pose_total and fps_value > 0:
                    eta = (pose_total - current) / fps_value
                emit(ProgressUpdate(min(72.0, max(46.0, 46.0 + 26.0 * ratio)),
                                    "GPU/CPU 球路追踪", update.message,
                                    current, pose_total, fps_value, eta))
            players, ball = _analyze_clip(video_path, segment_config, backend, current, scene.court,
                                          table=_apply_crop_to_table(table, crop_rect)
                                          if scene is calibration_scene else None,
                                          span=decode_span, context=context,
                                          crop_rect=crop_rect,
                                          pose_progress_callback=clip_pose_progress if progress_callback is not None else None,
                                          ball_progress_callback=clip_ball_progress if progress_callback is not None else None,
                                          **options)
            pose_done += len(span)
            if current.get("identity_ambiguous"):
                scene.identity_ambiguous = True
            local_results[index] = players, ball
        if reference_video is not None:
            ref_info = {}
            info.update(reference_video=str(reference_video), reference_compute=ref_info)
            ref_config = replace(config, preview_ids=(), court_roi=None)
            with _timed(timings, "court"):
                ref_court = detect_court(reference_video, table=table)
            reference, ref_ball = _analyze_clip(reference_video, ref_config, backend, ref_info, ref_court,
                                                table=table, span=None, context=None, **options)
            ref_info["court"] = ref_court

    for scene in scenes:
        if scene.identity_ambiguous:
            warnings.append(f"机位 {scene.scene_id} 的球员身份存在歧义，请核对编号")
    with _timed(timings, "metrics"):
        hands_by_scene = {}
        for scene_id, indexed_spans in spans_by_scene.items():
            preview_hands = (tracking_anchor.handedness if tracking_anchor is not None
                             and tracking_anchor.scene_id == scene_id else {})
            hands_by_scene[scene_id] = {
                **preview_hands,
                **_scene_hands(scene_anchors.get(scene_id), tracking_anchor, indexed_spans, local_results, fps),
                **keyframe_hands_by_scene.get(scene_id, {}),
            }
        first_impacts, results = {}, {}
        rally_starts = [rally.start_frame for rally in rallies]
        for index, (span, _, scene) in enumerate(segments):
            players, ball = local_results[index]
            measured_players = players
            if legacy_selection and requested and set(requested) <= players.keys():
                measured_players = {key: players[key] for key in requested}
            hands = {key: side for key, side in hands_by_scene[scene.scene_id].items()
                     if side in ("left", "right")}
            if hands.keys() & measured_players.keys():
                strokes, metrics = _measure_strokes(
                    measured_players, ball, {key: _segment(seq, hands.get(key, "auto"))
                                             for key, seq in measured_players.items()})
            else:
                strokes, metrics = _measure(measured_players, ball)
            for swings in strokes.values():
                for stroke in swings:
                    impact = span.start_frame + stroke.impact_frame
                    rally = bisect_right(rally_starts, impact) - 1
                    first_impacts[rally] = min(first_impacts.get(rally, impact), impact)
            results[index] = players, ball, strokes, metrics
        _classify_segments(segments, results, rallies, first_impacts)
        sequences, ball, measured = _combine_segments(analysis_video, segments, results, scenes, rallies)
    emit(ProgressUpdate(75.0, "分拍与技术识别", "指标、DTW 与技术识别完成", pose_total, pose_total, 0.0, None))
    if config.enable_api_stroke_refiner:
        with _timed(timings, "api_stroke_refiner"):
            strokes, _ = measured
            warnings.extend(refine_strokes(video_path, sequences, {
                key: swings for key, swings in strokes.items() if key and (not requested or key in requested)
            }, config, progress_callback=emit, crop_rect=crop_rect))
    for current in segment_info.values():
        info.update({key: value for key, value in current.items() if key != "identity_ambiguous"})
    info.update(locked_players=sorted({number for current in segment_info.values()
                                      for number in current.get("locked_players", ())}),
                analysis_seconds=sum(d.get("analysis_seconds", 0.) for d in segment_info.values()),
                pose_seconds=sum(d.get("pose_seconds", 0.) for d in segment_info.values()),
                batch_size=max((d.get("batch_size", 0) for d in segment_info.values()), default=0),
                fp16_active=any(d.get("fp16_active", False) for d in segment_info.values()))
    info["pose_fps"] = timeline.frame_count / info["pose_seconds"] if info["pose_seconds"] else 0.
    if ball is not None:
        info["ball_diagnostics"] = {field.name: getattr(ball.diagnostics, field.name)
                                    for field in fields(BallDiagnostics)}
        info["ball_diagnostics"]["detection_rate"] = ball.diagnostics.detection_rate
    summary = dict(start_sec=bounds.start_frame / fps, end_sec=bounds.end_frame / fps,
                   kept_ratio=timeline.frame_count / len(bounds),
                   skipped_idle_sec=skipped_idle_seconds(rallies, fps),
                   skip_mode=clip.skip_mode, export_mode=clip.export_mode, scene_mode=clip.scene_mode,
                   preset=clip.preset)
    court = (primary.court if primary is not None and primary.court is not None else
             next((scene.court for scene in scenes if scene.court is not None), None))
    emit(ProgressUpdate(85.0, "标注视频导出编码", "开始导出标注视频", pose_total, pose_total, 0.0, None))
    report = _finish(video_path, out_dir, sequences, info, config, target_players, ball, started,
                   court, reference, ref_ball, measured=measured, timeline=timeline, clip_summary=summary,
                   scenes=scenes, rallies=rallies, stage_timings=timings, warnings=warnings,
                   progress_callback=progress_callback, crop_rect=crop_rect)
    emit(ProgressUpdate(97.0, "报告与图表生成完成", "报告与图表已生成", pose_total, pose_total, 0.0, None))
    emit(ProgressUpdate(100.0, "报告与图表生成完成", "分析完成", pose_total, pose_total, 0.0, 0.0))
    return report


def _synthetic_sequence(frame_count: int = 90) -> PoseSequence:
    """右手交替向内、向外挥拍，三个速度峰位于约 0.5、1.5、2.5 秒。"""
    frames = []
    for i in range(frame_count):
        t = i % 30 - 15
        direction = 1 if i // 30 % 2 == 0 else -1
        width = (4, 5, 3.5)[i // 30 % 3]
        swing = direction * math.tanh(t / width)
        lift = (1, .65, 1.25)[i // 30 % 3] * math.exp(-(t / 6) ** 2)
        y = .62 - .025 * lift
        points = [Landmark(0, 0, visibility=0) for _ in range(33)]
        coords = {
            0: (.50, .20), 11: (.405, .32), 12: (.595, .32 - .05 * lift),
            13: (.36, .445), 14: (.65 - .05 * swing, .465 - .04 * lift),
            15: (.39, .55), 16: (.58 - .16 * swing, .45 - .018 * lift),
            23: (.44, y), 24: (.56, y), 25: (.395, .76), 26: (.625, .765),
            27: (.41, .91), 28: (.605, .91), 31: (.37, .92), 32: (.65, .92),
        }
        for k, (x, v) in coords.items():
            points[k] = Landmark(x, v)
        frames.append(PoseFrame(i, i / 30, points, 640, 480))
    return PoseSequence(frames, 30, 640, 480)


def _demo_player(right):
    source = _synthetic_sequence(105)
    frames = []
    for i in range(90):
        j = min(96, max(24, i+15)) if right else i
        points = []
        shift = .012*math.sin((j-15)*math.pi/15)
        for point in source.frames[j].landmarks:
            x = .18 + .58*(point.x-.5) + shift
            points.append(Landmark(1-x if right else x, point.y, visibility=point.visibility))
        wrist = points[16]
        points[20] = Landmark(wrist.x + (-.035 if right else .035), wrist.y-.022)
        points[23].x += shift
        points[24].x += shift
        frames.append(PoseFrame(i, i/30, points, 640, 480))
    return PoseSequence(frames, 30, 640, 480)


def demo(out_dir="out_demo", *, target_players="all", enable_reid=False, track_ball=True,
         progress_callback=None) -> AnalysisReport:
    def emit(update):
        if progress_callback is not None:
            progress_callback(update)

    started = perf_counter()
    emit(ProgressUpdate(0.0, "准备分析", "开始生成演示视频", 0, 90, 0.0, None))
    first, second = _demo_player(False), _demo_player(True)
    source = make_synthetic_video(Path(out_dir) / "demo.mp4", first, second)
    emit(ProgressUpdate(18.0, "台网与球员锚点标定", "演示场景标定完成", 0, 90, 0.0, None))
    table = TableConfig(320, 264, 287, 400)
    court = detect_court(source, table, (120, 287, 520, 306))
    tracker = PlayerTracker(first.fps, enable_reid, court=court)
    history = []
    for i, _, image in read_video(source):
        poses = [first.frames[i], second.frames[i]]
        history.append(tracker.update(i, poses[::-1] if i % 2 else poses, image))
        if progress_callback is not None:
            elapsed = max(perf_counter() - started, 1e-9)
            fps = len(history) / elapsed
            eta = (90 - len(history)) / fps if fps > 0 else None
            emit(ProgressUpdate(18.0 + 28.0 * len(history) / 90.0,
                                "GPU/CPU 姿态估计",
                                f"已处理 {len(history)} / 90 帧", len(history), 90, fps, eta))
    info = dict(mode="synthetic-demo", template="auto", pose_device="synthetic",
                backend="synthetic", enable_reid=enable_reid)
    sequences = stable_sequences(history, first.fps, first.width, first.height,
                                 court=court, max_players=2, info=info)
    info.update(ball_device="cpu" if track_ball else "off",
                ball_backend="motion_cpu" if track_ball else "off")
    def ball_progress(update):
        emit(ProgressUpdate(46.0 + 26.0 * min(1.0, max(0.0, update.percent) / 100.0),
                            "GPU/CPU 球路追踪", update.message, update.current, update.total,
                            update.fps, update.eta_sec))
    ball = (detect_ball(source, first, table, court=court, players=sequences, info=info,
                        progress_callback=ball_progress if track_ball else None)
            if track_ball else None)
    emit(ProgressUpdate(75.0, "分拍与技术识别", "技术识别完成", 90, 90, 0.0, None))
    report = _finish(source, out_dir, sequences, info, ComputeConfig(), target_players, ball, started, court,
                           progress_callback=progress_callback, crop_rect=info.get("crop_rect"))
    emit(ProgressUpdate(97.0, "报告与图表生成完成", "报告与图表已生成", 90, 90, 0.0, None))
    emit(ProgressUpdate(100.0, "报告与图表生成完成", "演示分析完成", 90, 90, 0.0, 0.0))
    return report


run_demo = demo
