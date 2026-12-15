"""训练视频、参考视频与离线演示共用的分析流程。"""

import math
from pathlib import Path
from statistics import mean

from .comparison import dtw_compare, generate_suggestions, load_builtin_template
from .metrics import compute_stroke_metrics
from .models import AnalysisReport, ComparisonResult, Landmark, PoseFrame, PoseSequence
from .pose import extract_pose_sequence
from .reporting import build_analysis_report, export_report
from .segmentation import segment_strokes
from .video import make_synthetic_video, write_annotated_video


def _segment_and_measure(sequence):
    strokes = segment_strokes(sequence)
    metrics = []
    for index, stroke in enumerate(strokes):
        metric = compute_stroke_metrics(sequence, stroke)
        metric.stroke_index = index
        metrics.append(metric)
    return strokes, metrics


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


def _analyze_sequence(input_video, sequence, out_dir, reference_sequence=None,
                      metadata=None, template="auto") -> AnalysisReport:
    strokes, metrics = _segment_and_measure(sequence)
    references = None
    info = dict(metadata or {})
    info["pose_frames"] = sum(bool(f.landmarks) for f in sequence.frames)
    if not strokes:
        info["notice"] = ("未检测到人体，请检查画面与光照。" if not info["pose_frames"]
                          else "未检测到有效挥拍，请确保手腕可见且动作完整。")
    elif info["pose_frames"] < len(sequence.frames) * .5:
        info["notice"] = (f"仅 {info['pose_frames']}/{len(sequence.frames)} 帧检出人体，"
                          "分拍和指标可能不可靠，请对照原视频检查。")
    if reference_sequence is not None:
        _, references = _segment_and_measure(reference_sequence)
        if not references:
            info["reference_notice"] = "参考视频未检测到有效挥拍，本次跳过对比。"
        elif sum(bool(f.landmarks) for f in reference_sequence.frames) < len(reference_sequence.frames) * .5:
            info["reference_notice"] = "参考视频中检出人体的帧不足一半，请谨慎解读对比结果。"
    comparisons = [_compare(s, m, references, template) for s, m in zip(strokes, metrics)]
    report = build_analysis_report(input_video, sequence, strokes, metrics,
                                   _summary(comparisons), metadata=info)
    report.comparisons = comparisons
    output = Path(out_dir)
    annotated = write_annotated_video(input_video, output / "annotated.mp4", sequence, strokes)
    report.output_files["annotated_video"] = str(annotated)
    export_report(report, output)
    return report


def analyze_video(video_path, out_dir, reference_video=None, backend="mediapipe",
                  template="auto", **pose_options) -> AnalysisReport:
    if template not in ("auto", "forehand", "backhand"):
        raise ValueError("模板仅支持 auto、forehand 或 backhand")
    if reference_video is not None and template != "auto":
        raise ValueError("请在参考视频和指定模板中任选一个")
    target = (Path(out_dir) / "annotated.mp4").resolve()
    if any(target == Path(p).resolve() for p in (video_path, reference_video) if p is not None):
        raise ValueError("请换一个输出目录，以免覆盖原视频")
    sequence = extract_pose_sequence(video_path, backend=backend, **pose_options)
    reference = None
    info = {"backend": backend, "template": template}
    if reference_video is not None:
        reference = extract_pose_sequence(reference_video, backend=backend, **pose_options)
        info["reference_video"] = str(reference_video)
    return _analyze_sequence(video_path, sequence, out_dir, reference, info, template)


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


def demo(out_dir="out_demo") -> AnalysisReport:
    sequence = _synthetic_sequence()
    source = make_synthetic_video(Path(out_dir) / "demo.mp4", sequence)
    return _analyze_sequence(source, sequence, out_dir, metadata={"mode": "synthetic-demo"})


run_demo = demo
