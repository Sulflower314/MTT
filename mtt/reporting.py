"""Analysis report construction and local file export."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import fields, is_dataclass
from enum import Enum
from html import escape
from itertools import zip_longest
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

import numpy as np

from .models import TECHNIQUES, AnalysisReport, ComparisonResult, PoseSequence, Stroke, StrokeMetrics


def build_analysis_report(
    input_video: str | Path,
    sequence: PoseSequence | None = None,
    strokes: Iterable[Stroke] | None = None,
    metrics: Iterable[StrokeMetrics] | None = None,
    comparison: ComparisonResult | None = None,
    output_files: dict[str, str] | None = None,
    metadata: dict[str, Any] | None = None,
    **kwargs: Any,
) -> AnalysisReport:
    """Create the common report object shared by CLI and Streamlit."""
    if sequence is None:
        sequence = kwargs.pop("pose_sequence", None)
    if sequence is None:
        raise ValueError("sequence is required")
    stroke_items = list(strokes or [])
    metric_items = list(metrics or [])
    return AnalysisReport(
        input_video=str(input_video),
        fps=float(sequence.fps),
        frame_count=len(sequence.frames),
        strokes=stroke_items,
        metrics=metric_items,
        comparison=comparison,
        output_files=dict(output_files or {}),
        metadata=dict(metadata or {}),
    )


def _json_value(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _json_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Enum):
        return _json_value(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (bytes, bytearray, memoryview, np.bytes_)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (complex, np.complexfloating)):
        return str(complex(value)) if (math.isfinite(value.real) and math.isfinite(value.imag)) else None
    if isinstance(value, np.generic):
        item = value.item()
        return str(item) if item is value else _json_value(item)
    if isinstance(value, (list, tuple, set)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(_json_value(key)): _json_value(item) for key, item in value.items()}
    return value


def _metric_rows(metrics: list[StrokeMetrics]) -> tuple[list[str], list[dict[str, Any]]]:
    names = [field.name for field in fields(StrokeMetrics)]
    rows: list[dict[str, Any]] = []
    for metric in metrics:
        row = _json_value(metric)
        row["feature_series"] = json.dumps(row.get("feature_series", {}), ensure_ascii=False)
        rows.append({name: row.get(name, "") for name in names})
    return names, rows


LABELS = {"forehand": "正手攻", "backhand": "反手攻", "other": "其他"}
PHASES = {"backswing": "引拍", "impact": "击球", "follow_through": "随挥"}
FEATURES = {"elbow_angle": "肘角°", "knee_angle": "膝角°", "wrist_speed": "腕速",
            "center_of_mass_y": "髋高变化", "shoulder_hip_twist": "肩髋夹角°",
            "backswing_to_impact_seconds": "引拍时长 s"}
COLUMNS = {"elbow_angle_start": "起始肘角°", "elbow_angle_impact": "击球肘角°",
           "elbow_angle_range": "肘角范围°", "shoulder_hip_twist": "肩髋夹角峰值°",
           "wrist_peak_speed": "腕速峰值", "backswing_to_impact_seconds": "引拍时长 s",
           "center_of_mass_excursion": "髋部起伏", "knee_angle_start": "起始膝角°",
           "trunk_lean": "躯干前倾角°", "shoulder_tilt": "双肩倾斜角°",
           "stance_width": "步法跨距", "lateral_excursion": "重心横移幅度",
           "ankle_angle": "踝角°", "wrist_angle": "腕角°",
           "impact_offset_x": "击球水平偏移", "impact_offset_y": "击球垂直偏移",
           "knee_angle_impact": "击球膝角°", "knee_angle_range": "膝角范围°"}


FEATURES.update(COLUMNS)
FEATURES.update(center_of_mass_x="髋部横移", shoulder_hip_twist="肩髋夹角°")


def technique_name(stroke):
    return TECHNIQUES.get(stroke.technique, stroke.technique_zh or TECHNIQUES["unknown"])


def technique_distribution(strokes):
    return {row["技术细类"]: row["拍数"] for row in technique_distribution_table(strokes)}


def technique_distribution_table(strokes):
    groups = defaultdict(list)
    for stroke in strokes:
        groups[technique_name(stroke)].append(stroke.technique_confidence)
    return [{"技术细类": name, "拍数": len(scores), "平均置信度": f"{mean(scores):.0%}"}
            for name, scores in sorted(groups.items(), key=lambda item: -len(item[1]))]


def technique_source_label(stroke):
    source = stroke.technique_source
    return {"api_vision": "API 视觉精判 (api_vision)", "api_text": "API 文本精判 (api_text)",
            "api": "API 精判", "local_rules": "本地规则", "local": "本地规则"}.get(source, source)


def court_source_label(court):
    return {"manual": "手动校正", "auto": "自动识别", "fallback": "默认布局",
            "api_vision": "API 视觉标定 (api_vision)"}.get(court.source, court.source)


def _seconds(value):
    return "—" if value is None else f"{value:.3f}"


def _time_range(start, end):
    return "—" if start is None or end is None else f"{_seconds(start)} → {_seconds(end)}"


def scene_table(scenes, rallies=()):
    ranges = {}
    for rally in rallies:
        if rally.export_start_sec is not None:
            entry = ranges.setdefault(rally.scene_id, [rally.export_start_sec, None])
            entry[1] = rally.export_end_sec
    return [{"机位": str(s.scene_id), "原片范围 s": _time_range(s.start_sec, s.end_sec),
             "导出范围 s": _time_range(*ranges.get(s.scene_id, (None, None))),
             "类型": s.kind, "主机位": "是" if s.is_primary else "否",
             "球台": f"{s.table_confidence:.0%}" if s.has_table else "未识别",
             "标定来源": court_source_label(s.court) if s.court else "—",
             "身份确认": "待确认" if s.identity_ambiguous else "—",
             "统计": json.dumps(_json_value(s.stats), ensure_ascii=False) if s.stats else "—"}
            for s in scenes]


def rally_table(rallies):
    return [{"回合": str(r.rally_id), "机位": str(r.scene_id),
             "原片范围 s": _time_range(r.start_sec, r.end_sec),
             "导出范围 s": _time_range(r.export_start_sec, r.export_end_sec),
             "选择": "保留" if r.selected else "跳过", "状态": r.status, "原因": r.reason or "—"}
            for r in rallies]


def clip_overview(summary):
    lines = []
    if "start_sec" in summary and "end_sec" in summary:
        lines.append(f"原片分析范围 {_time_range(summary['start_sec'], summary['end_sec'])} 秒")
    if "kept_ratio" in summary:
        ratio = summary["kept_ratio"]
        lines.append(f"保留 {ratio:.1%} · 跳过 {1-ratio:.1%}"
                     f" · 跳过空闲 {summary.get('skipped_idle_sec', 0):.2f} 秒")
    modes = (("跳过模式", "skip_mode"), ("导出模式", "export_mode"),
             ("机位模式", "scene_mode"), ("预设", "preset"))
    if settings := [f"{label} {summary[key]}" for label, key in modes if key in summary]:
        lines.append(" · ".join(settings))
    return lines


def export_frame(report, frame, rally=None):
    """将原片帧映射到标注视频。紧凑导出跳过的帧没有对应帧。"""
    if report.clip_summary.get("export_mode") == "full" or not report.rallies:
        return frame
    if rally is None or not rally.start_frame <= frame < rally.end_frame:
        rally = next((r for r in report.rallies if r.start_frame <= frame < r.end_frame), None)
    if rally is None or rally.export_start_sec is None or rally.export_end_sec is None:
        return None
    start = round(rally.export_start_sec * report.fps)
    for span in rally.kept_spans:
        if frame in span:
            return start + frame - span.start_frame
        start += len(span)
    if rally.kept_spans:
        return None
    end = round(rally.export_end_sec * report.fps)
    if end - start != rally.end_frame - rally.start_frame:
        return None
    return start + frame - rally.start_frame


def metric_table(report, timeline_report=None):
    rallies = {r.rally_id: r for r in timeline_report.rallies} if timeline_report else {}
    rows = []
    for n, (metric, stroke) in enumerate(zip_longest(report.metrics, report.strokes), 1):
        label = metric.label if metric is not None else stroke.label
        row = {"拍次": str(n), "类型": LABELS.get(label, label),
               "技术细类": technique_name(stroke) if stroke else "—",
               "技术置信度": f"{stroke.technique_confidence:.0%}" if stroke else "—",
               "判定来源": technique_source_label(stroke) if stroke else "—",
               "判定依据": (stroke.technique_evidence or "—") if stroke else "—",
               "技术建议": (stroke.technique_advice or "—") if stroke else "—"}
        if stroke is not None:
            row["腕峰帧 → 击球帧"] = f"{stroke.raw_impact_frame} → {stroke.impact_frame}"
            row["校核"] = "球路触拍" if stroke.impact_source == "ball_contact" else "腕速峰值"
            row["击球时刻 s"] = f"{stroke.impact_frame/report.fps:.2f}"
            if timeline_report and timeline_report.clip_summary:
                frame = export_frame(timeline_report, stroke.impact_frame, rallies.get(stroke.rally_id))
                row.update({"机位": str(stroke.scene_id or "—"), "回合": str(stroke.rally_id or "—"),
                            "导出击球 s": _seconds(None if frame is None else frame / report.fps)})
        for key, label in COLUMNS.items():
            value = getattr(metric, key, None)
            row[label] = "—" if value is None else f"{value:.3f}"
        rows.append(row)
    return rows


def _summary(report):
    counts = [f"{label} {sum(s.label == k for s in report.strokes)}"
              for k, label in LABELS.items()]
    lines = [f"{report.frame_count} 帧 · {report.fps:.2f} FPS · 共 {len(report.strokes)} 拍",
             " / ".join(counts)]
    for key in ("notice", "reference_notice", "coach_notice"):
        if key in report.metadata:
            lines.append(report.metadata[key])
    if report.comparison:
        lines.append(f"平均归一化 DTW 距离 {report.comparison.normalized_distance:.3f}，越小越接近参考动作。")
    lines.append("腕速单位为归一化坐标/秒，髋部起伏为画面高度比例。角度采用二维投影，缺测用 — 表示。")
    lines.append("跨距、横移和水平偏移按画面宽度归一化，垂直偏移按画面高度归一化。向右、向下为正。")
    if getattr(report, "coach", ""):
        label = "AI 教练深度点评" if report.metadata["coach_source"] == "api" else "本地规则建议"
        lines.append(f"{label}　{report.coach}")
    return lines


def overview(report):
    info = report.metadata
    lines = clip_overview(report.clip_summary)
    if report.stage_timings:
        timings = " · ".join(f"{stage} {seconds:.2f} 秒" for stage, seconds in report.stage_timings.items())
        lines.append(f"阶段耗时 · {timings}")
    ambiguous = [str(scene.scene_id) for scene in report.scenes if scene.identity_ambiguous]
    if ambiguous:
        lines.append(f"球员身份待确认 · 机位 {'、'.join(ambiguous)}")
    lines.extend(report.warnings)
    if "compute_mode" in info:
        lines.append(f"计算模式 {info['compute_mode']} · 姿态 {info['pose_device']} "
                     f"({info['backend']}) · 球追踪 {info['ball_device']}")
    if "pose_fps" in info:
        lines.append(f"{info.get('gpu_name') or 'CPU'} · Batch {info['batch_size']} · "
                     f"FP16 {'开' if info['fp16_active'] else '关'} · "
                     f"流水线 {'开' if info.get('pipeline_active') else '关'} · 球检测 {info['ball_backend']}")
        lines.append(f"姿态推理 {info['pose_fps']:.1f} FPS · 处理 {info['total_fps']:.1f} FPS "
                     f"· 耗时 {info['total_seconds']:.2f} 秒（含标注视频）")
    for key in ("pose_fallback", "ball_fallback"):
        if key in info:
            lines.append(info[key])
    if report.court:
        court = report.court
        source = court_source_label(court)
        view = "左右对打" if court.orientation == "side" else "远近对打"
        lines.append(f"球台与球网 · {source} · {view} · 置信度 {court.confidence:.0%}")
        if court.confidence < .5:
            lines.append("台网定位置信度较低，请预览并校正台面范围。")
        locked = [str(p.player_id) for p in report.players if p.metadata.get("clothing_locked")]
        if locked:
            lines.append("衣着模板已锁定球员 " + "、".join(locked))
    ball = report.ball
    if ball is not None and ball.diagnostics.total_frames:
        d = ball.diagnostics
        lines.append(f"球检出率 {d.detection_rate:.1%}（实测 {d.detected_frames}/{d.total_frames} 帧）"
                     f" · ROI 放大找回 {d.roi_recovered} 帧")
        lines.append(f"候选剔除 · 包络外 {d.envelope_rejected} · 静态 {d.static_rejected}"
                     f" · 人体 {d.body_rejected} · 动作无关 {d.action_rejected}")
    if ball is None:
        lines.append("未开启球追踪。")
    elif ball.speed_px_s is None:
        lines.append("未检出连续球路，击球时刻采用腕速峰值。")
    else:
        speed = f"{ball.speed_px_s:.1f} px/s"
        if ball.speed_m_s is not None:
            speed += f"（{ball.speed_m_s:.2f} m/s）"
        lines.append(f"球路 {len(ball.points)} 帧 · 平均球速约 {speed} · 旋转趋势 {ball.spin}")
        lines.append(ball.spin_reason)
        heights = [event["height_cm"] for event in ball.crossings]
        if heights:
            lines.append(f"过网 {len(heights)} 次 · 球心相对网顶平均高度约 {sum(heights)/len(heights):.1f} cm")
        lines.append(f"弹台 {len(ball.bounces)} 次 · 触拍校核 {len(ball.contacts)} 次")
        if ball.calibration.get("estimated"):
            source = {"edge": "画面横边", "auto": "台网自动识别",
                      "manual": "部分手动标定"}.get(ball.calibration["source"], "画面比例")
            lines.append(f"参考线含{source}估值，速度与高度仅供参考，建议用侧视视频手动标定。")
    return lines


def comparison_details(result):
    if not result:
        return ["没有匹配的参考动作或有效特征，已跳过对比。"]

    def errors(values):
        return " · ".join(f"{FEATURES.get(k, k)} {v:.3f}" for k, v in values.items())

    lines = [f"{result.reference} · 归一化 DTW 距离 {result.normalized_distance:.3f}",
             "平均差异　" + errors(result.feature_distances)]
    for phase, values in result.phase_distances.items():
        lines.append(PHASES[phase] + "　" + errors(values))
    return lines + (result.suggestions or ["各项平均差异均在提示阈值内。"])


def _sections(report):
    if report.players:
        for player in report.players:
            yield f"{player.player_id} 号球员", player, Path(player.output_files["chart"]).name
    else:
        yield "分析结果", report, "metrics.png"


def _markdown_table(rows):
    if not rows:
        return []

    def row_line(values):
        return "| " + " | ".join(escape(str(v)).replace("|", r"\|").replace("\n", " ") for v in values) + " |"

    names = list(rows[0])
    return [row_line(names), row_line(["---"] * len(names)),
            *(row_line(row.get(key, "—") for key in names) for row in rows)]


def _html_table(rows):
    if not rows:
        return ""
    names = list(rows[0])
    header = "".join(f"<th>{escape(key)}</th>" for key in names)
    body = ["<tr>" + "".join(f'<td>{escape(str(row.get(key, "—")))}</td>' for key in names) + "</tr>"
            for row in rows]
    return f'<div><table><thead><tr>{header}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def _timeline_tables(report):
    if report.scenes:
        yield "机位", scene_table(report.scenes, report.rallies)
    if report.rallies:
        yield "回合与导出时间", rally_table(report.rallies)


def _markdown(report):
    lines = ["# MTT 乒乓球动作分析", "", f"输入视频　{escape(report.input_video)}", ""]
    lines.extend(f"- {escape(s)}" for s in overview(report))
    if "annotated_video" in report.output_files:
        lines.extend(["", "[查看标注视频](annotated.mp4)"])
    for title, rows in _timeline_tables(report):
        lines.extend(["", f"## {title}", "", *_markdown_table(rows)])
    for title, player, chart in _sections(report):
        lines.extend(["", f"## {title}", ""])
        for s in _summary(player):
            lines.extend("- " + escape(line) for line in s.splitlines())
        lines.extend(_player_markdown(player, chart, report))
    return "\n".join(lines) + "\n"


def _player_markdown(report, chart, timeline_report):
    lines = []
    if distribution := technique_distribution_table(report.strokes):
        lines.extend(["", "### 技术细类分布", "", *_markdown_table(distribution)])
    lines.extend(["", "### 逐拍指标", "", f"![动作指标]({chart})", ""])
    lines.extend(_markdown_table(metric_table(report, timeline_report)))
    lines.extend(["", "### 模板对比与改进建议", ""])
    for i, result in enumerate(report.comparisons or ([report.comparison] if report.comparison else []), 1):
        lines.extend([f"#### 第 {i} 拍", ""])
        lines.extend(f"- {line}" for line in comparison_details(result))
        lines.append("")
    return lines


def _player_html(report, chart_name, timeline_report):
    table = _html_table(metric_table(report, timeline_report))
    distribution = _html_table(technique_distribution_table(report.strokes))
    details = []
    for i, result in enumerate(report.comparisons or ([report.comparison] if report.comparison else []), 1):
        items = "".join(f"<li>{escape(s)}</li>" for s in comparison_details(result))
        details.append(f"<article><h3>第 {i} 拍</h3><ul>{items}</ul></article>")
    summary = "".join(f"<p>{escape(s)}</p>" for s in _summary(report))
    if distribution:
        summary += f'<h3>技术细类分布</h3>{distribution}'
    return (summary + f'<h3>逐拍指标</h3><img src="{escape(chart_name)}" alt="动作指标">'
            f'{table}<h3>模板对比与改进建议</h3>{"".join(details)}')


def _html(report):
    summary = "".join(f"<p>{escape(line)}</p>" for line in overview(report))
    tables = "".join(f"<h2>{title}</h2>{_html_table(rows)}" for title, rows in _timeline_tables(report))
    sections = "".join(f"<h2>{title}</h2>{_player_html(player, chart, report)}"
                       for title, player, chart in _sections(report))
    video = '<a href="annotated.mp4">打开标注视频</a>' if "annotated_video" in report.output_files else ""
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MTT 乒乓球动作分析</title>
<style>
body{{font:16px/1.7 "Microsoft YaHei",sans-serif;color:#173448;max-width:1120px;margin:2rem auto;padding:0 4%}}
h1,h2,h3,a{{color:#006859}}h2{{border-top:1px solid #d1e1e5;padding-top:1rem}}
table{{border-collapse:collapse;white-space:nowrap}}th,td{{padding:8px 12px;text-align:right}}
th,article{{background:#eff7f6}}td{{border-bottom:1px solid #dde8eb}}div{{overflow:auto}}
article{{padding:4px 20px;margin:16px 0}}img{{max-width:100%}}li{{margin:6px 0}}
</style></head><body><h1>MTT 乒乓球动作分析</h1>
<p>{escape(report.input_video)}　{video}</p>{summary}{tables}
{sections}
</body></html>"""


def _write_chart(report, path):
    from matplotlib.figure import Figure
    from matplotlib.font_manager import get_font_names
    from matplotlib.ticker import MaxNLocator

    names = get_font_names()
    font = next((name for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC")
                 if name in names), None)
    figure = Figure(figsize=(11, 10), layout="constrained")
    specs = [("wrist_peak_speed", "腕速峰值 / 秒", "Wrist speed / s", "#027869"),
             ("elbow_angle_impact", "击球肘角 (°)", "Elbow (deg)", "#dd682d"),
             ("knee_angle_impact", "击球膝角 (°)", "Knee (deg)", "#3462a4")]
    extra = {"trunk_lean": "Trunk lean", "shoulder_tilt": "Shoulder tilt",
             "stance_width": "Stance", "lateral_excursion": "Hip shift",
             "ankle_angle": "Ankle", "impact_offset_x": "Wrist X",
             "impact_offset_y": "Wrist Y", "wrist_angle": "Wrist angle",
             "shoulder_hip_twist": "Shoulder / hip"}
    specs.extend((key, COLUMNS[key], en, "#027869") for key, en in extra.items())
    for ax, (key, cn, en, color) in zip(figure.subplots(4, 3).flat, specs):
        values = [getattr(m, key) for m in report.metrics]
        ax.plot(range(1, len(values)+1), [None if x is None else round(x, 3) for x in values],
                "o-", color=color, linewidth=2)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.set_title(cn if font else en, fontfamily=font)
        ax.set_xlabel("拍次" if font else "Stroke", fontfamily=font)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
        if not any(v is not None for v in values):
            ax.text(.5, .5, "No data", ha="center", transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
    figure.savefig(path, dpi=125)


def export_report(report: AnalysisReport, out_dir: str | Path) -> dict[str, Path]:
    """Write HTML, Markdown, JSON, CSV and PNG report artifacts."""
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    chart_path = output_dir / "metrics.png"
    json_path = output_dir / "report.json"
    markdown_path = output_dir / "report.md"
    html_path = output_dir / "report.html"
    csv_path = output_dir / "metrics.csv"
    scenes = {scene.scene_id: scene for scene in report.scenes}

    for index, player in enumerate(report.players or [report]):
        stem = f"player_{player.player_id}_metrics" if index else "metrics"
        chart, csv_file = output_dir / (stem+".png"), output_dir / (stem+".csv")
        _write_chart(player, chart)
        headers, rows = _metric_rows(player.metrics)
        headers += ["player_id", "raw_impact_frame", "impact_frame", "impact_source", "scene_id", "court_source",
                    "speed_m_s", "spin", "technique", "technique_zh", "technique_confidence",
                    "technique_source", "technique_evidence", "technique_advice", "technique_distribution"]
        distribution = json.dumps(technique_distribution(player.strokes), ensure_ascii=False)
        with csv_file.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=headers)
            writer.writeheader()
            for i, (row, stroke) in enumerate(zip_longest(rows, player.strokes)):
                if row is None:
                    row = {"stroke_index": i, "label": stroke.label}
                row.update(player_id=getattr(player, "player_id", 1), technique_distribution=distribution)
                if stroke is not None:
                    scene = scenes.get(stroke.scene_id)
                    if stroke.scene_id is None:
                        scene = next((s for s in report.scenes
                                      if s.start_frame <= stroke.impact_frame < s.end_frame), None)
                    court = scene.court if scene is not None else (None if scenes else report.court)
                    row.update(raw_impact_frame=stroke.raw_impact_frame, impact_frame=stroke.impact_frame,
                               impact_source=stroke.impact_source, scene_id=scene.scene_id if scene else stroke.scene_id,
                               court_source=court.source if court else "", technique=stroke.technique,
                               technique_zh=technique_name(stroke), technique_confidence=stroke.technique_confidence,
                               technique_source=stroke.technique_source, technique_evidence=stroke.technique_evidence,
                               technique_advice=stroke.technique_advice)
                    if report.ball:
                        row.update(speed_m_s=report.ball.speed_m_s, spin=report.ball.spin)
                writer.writerow(row)
        player.output_files.update(chart=str(chart), csv=str(csv_file))
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    html_path.write_text(_html(report), encoding="utf-8")

    files = {
        "html": html_path,
        "markdown": markdown_path,
        "json": json_path,
        "csv": csv_path,
        "chart": chart_path,
    }
    report.output_files.update({key: str(value) for key, value in files.items()})
    data = _json_value(report)
    for item, player in zip([data, *data["players"]], [report, *report.players]):
        item["technique_distribution"] = technique_distribution(player.strokes)
        for entry, stroke in zip(item["strokes"], player.strokes):
            entry["technique_zh"] = technique_name(stroke)
    if "kept_ratio" in report.clip_summary:
        data["clip_summary"]["skipped_ratio"] = 1 - report.clip_summary["kept_ratio"]
    if report.ball is not None:
        data["ball"]["diagnostics"]["detection_rate"] = report.ball.diagnostics.detection_rate
    data = _json_value(data)
    json_path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    return files


__all__ = ["build_analysis_report", "export_report"]
