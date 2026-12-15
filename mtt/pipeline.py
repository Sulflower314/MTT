"""训练视频、参考视频与离线演示共用的分析流程。"""

import math
from pathlib import Path
from statistics import mean

from .comparison import dtw_compare, generate_suggestions, load_builtin_template
from .metrics import compute_stroke_metrics
from .models import AnalysisReport, ComparisonResult, Landmark, PoseFrame, PoseSequence
from .ball import TableConfig, estimate_spin, track_ball as detect_ball
from .coach_api import coach_player
from .models import ComputeConfig, PlayerReport
from .pose import scheduled_poses
from .tracker import PlayerTracker, parse_players, stable_sequences
from .reporting import build_analysis_report, export_report
from .segmentation import refine_impacts, segment_strokes
from .video import make_synthetic_video, read_video, write_annotated_video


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


def _measure(sequences, ball):
    strokes = {key: segment_strokes(seq) for key, seq in sequences.items()}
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


def _ball(path, sequence, config, info, table, detector_factory):
    wants_gpu = config.ball_device == "gpu"
    try:
        detector = detector_factory() if detector_factory else None
        device = getattr(detector, "device", "cpu")
        if wants_gpu and device != "gpu":
            raise RuntimeError("球追踪 GPU 需要传入 device='gpu' 的 ball_detector_factory")
        if device == "gpu" and (config.ball_device == "cpu" or config.mode in ("cpu", "api")):
            raise ValueError("所选 CPU 模式不支持 GPU 球检测器")
        result = detect_ball(path, sequence, table, detector)
        info["ball_device"] = device
        return result
    except Exception as exc:
        if config.mode != "hybrid" or not (wants_gpu or detector_factory):
            raise
        info["ball_fallback"] = f"球检测器不可用，回退 CPU：{exc}"
        info["ball_device"] = "cpu"
        return detect_ball(path, sequence, table)


def _finish(path, out_dir, sequences, info, config, target_players, track_ball,
            table=None, detector_factory=None, reference=None):
    requested = parse_players(target_players)
    if requested and set(requested) - sequences.keys():
        raise ValueError(f"未检测到指定球员，可用编号为 {sorted(k for k in sequences if k)}")
    selected = {k: sequences[k] for k in requested} if requested else sequences
    first = next(iter(selected.values()))
    info.update(compute_mode=config.mode, target_players=target_players, ball_device="off")
    ball = _ball(path, first, config, info, table, detector_factory) if track_ball else None
    strokes, metrics = _measure(selected, ball)
    ref_metrics = {}
    if reference:
        ref_seq = next(iter(reference.values()))
        ref_ball = _ball(info["reference_video"], ref_seq, config, info["reference_compute"],
                         table, detector_factory) if track_ball else None
        _, ref_metrics = _measure(reference, ref_ball)
    players = []
    for key, seq in selected.items():
        refs = None
        if reference:
            ref_id = key if key in reference else next(iter(reference))
            refs = ref_metrics[ref_id]
        player = _player_report(key, seq, strokes[key], metrics[key], refs, info["template"])
        if reference and refs:
            frames = reference[ref_id].frames
            player.metadata["reference_player"] = ref_id
            if sum(bool(f.landmarks) for f in frames) < len(frames) * .5:
                player.metadata["reference_notice"] = "参考视频中检出人体的帧不足一半，请谨慎解读对比结果。"
        coach_player(player, ball, config)
        players.append(player)
    main = players[0]
    report = build_analysis_report(path, first, main.strokes, main.metrics, main.comparison,
                                   metadata={**info, **main.metadata})
    report.comparisons = main.comparisons
    report.players = players if main.player_id else []
    report.ball = ball
    output = Path(out_dir)
    annotated = write_annotated_video(path, output / "annotated.mp4", first, main.strokes,
                                      sequences=selected, strokes_by_player=strokes, ball=ball)
    report.output_files["annotated_video"] = str(annotated)
    export_report(report, output)
    return report


def analyze_video(video_path, out_dir, reference_video=None, backend="mediapipe",
                  template="auto", *, compute_config=None, target_players="all",
                  enable_reid=False, track_ball=True, table=None, ball_detector_factory=None,
                  **pose_options) -> AnalysisReport:
    if template not in ("auto", "forehand", "backhand"):
        raise ValueError("模板仅支持 auto、forehand 或 backhand")
    if reference_video is not None and template != "auto":
        raise ValueError("请在参考视频和指定模板中任选一个")
    target = (Path(out_dir) / "annotated.mp4").resolve()
    if any(target == Path(p).resolve() for p in (video_path, reference_video) if p is not None):
        raise ValueError("请换一个输出目录，以免覆盖原视频")
    parse_players(target_players)
    config = compute_config or ComputeConfig()
    info = {"template": template, "enable_reid": enable_reid}
    sequences = scheduled_poses(video_path, config, backend, info, enable_reid=enable_reid, **pose_options)
    reference = None
    if reference_video is not None:
        info.update(reference_video=str(reference_video), reference_compute={})
        reference = scheduled_poses(reference_video, config, backend, info["reference_compute"],
                                    enable_reid=enable_reid, **pose_options)
    return _finish(video_path, out_dir, sequences, info, config, target_players, track_ball,
                   table, ball_detector_factory, reference)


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


def demo(out_dir="out_demo", *, target_players="all", enable_reid=False, track_ball=True) -> AnalysisReport:
    first, second = _demo_player(False), _demo_player(True)
    source = make_synthetic_video(Path(out_dir) / "demo.mp4", first, second)
    tracker = PlayerTracker(first.fps, enable_reid)
    history = []
    for i, _, image in read_video(source):
        poses = [first.frames[i], second.frames[i]]
        history.append(tracker.update(i, poses[::-1] if i % 2 else poses, image))
    sequences = stable_sequences(history, first.fps, first.width, first.height)
    info = dict(mode="synthetic-demo", template="auto", pose_device="synthetic",
                backend="synthetic", enable_reid=enable_reid)
    return _finish(source, out_dir, sequences, info, ComputeConfig(), target_players, track_ball,
                   TableConfig(320, 264, 287, 400))


run_demo = demo
