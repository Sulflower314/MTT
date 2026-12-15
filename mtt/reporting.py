"""Analysis report construction and local file export."""

from __future__ import annotations

import csv
import json
from dataclasses import fields, is_dataclass
from html import escape
from pathlib import Path
from typing import Any, Iterable

from .models import AnalysisReport, ComparisonResult, PoseSequence, Stroke, StrokeMetrics, dataclass_to_dict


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
    if is_dataclass(value):
        return dataclass_to_dict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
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


def metric_table(report):
    rows = []
    for n, metric in enumerate(report.metrics, 1):
        row = {"拍次": str(n), "类型": LABELS.get(metric.label, metric.label)}
        if n <= len(report.strokes):
            stroke = report.strokes[n-1]
            row["腕峰帧 → 击球帧"] = f"{stroke.raw_impact_frame} → {stroke.impact_frame}"
            row["校核"] = "球路触拍" if stroke.impact_source == "ball_contact" else "腕速峰值"
            row["击球时刻 s"] = f"{report.strokes[n-1].impact_frame/report.fps:.2f}"
        for key, label in COLUMNS.items():
            value = getattr(metric, key)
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
    lines = []
    if "compute_mode" in info:
        lines.append(f"计算模式 {info['compute_mode']} · 姿态 {info['pose_device']} "
                     f"({info['backend']}) · 球追踪 {info['ball_device']}")
    if "pose_fps" in info:
        lines.append(f"{info['gpu_name'] or 'CPU'} · Batch {info['batch_size']} · "
                     f"FP16 {'开' if info['fp16_active'] else '关'} · "
                     f"流水线 {'开' if info['pipeline_active'] else '关'} · 球检测 {info['ball_backend']}")
        lines.append(f"姿态推理 {info['pose_fps']:.1f} FPS · 处理 {info['total_fps']:.1f} FPS "
                     f"· 耗时 {info['total_seconds']:.2f} 秒（含标注视频）")
    for key in ("pose_fallback", "ball_fallback"):
        if key in info:
            lines.append(info[key])
    if report.court:
        court = report.court
        source = {"manual": "手动校正", "auto": "自动识别", "fallback": "默认布局"}.get(
            court.source, court.source)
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
        lines.append(f"球路 {len(ball.points)} 帧 · 平均球速约 {ball.speed_px_s:.1f} px/s"
                     f"（{ball.speed_m_s:.2f} m/s）· 旋转趋势 {ball.spin}")
        lines.append(ball.spin_reason)
        heights = [event["height_cm"] for event in ball.crossings]
        if heights:
            lines.append(f"过网 {len(heights)} 次 · 球心相对网顶平均高度约 {sum(heights)/len(heights):.1f} cm")
        lines.append(f"弹台 {len(ball.bounces)} 次 · 触拍校核 {len(ball.contacts)} 次")
        if ball.calibration["estimated"]:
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


def _markdown(report):
    lines = ["# MTT 乒乓球动作分析", "", f"输入视频　{escape(report.input_video)}", ""]
    lines.extend(f"- {escape(s)}" for s in overview(report))
    if "annotated_video" in report.output_files:
        lines.extend(["", "[查看标注视频](annotated.mp4)"])
    for title, player, chart in _sections(report):
        lines.extend(["", f"## {title}", ""])
        for s in _summary(player):
            lines.extend("- " + escape(line) for line in s.splitlines())
        lines.extend(_player_markdown(player, chart))
    return "\n".join(lines) + "\n"


def _player_markdown(report, chart):
    lines = ["", "### 逐拍指标", "", f"![动作指标]({chart})", ""]
    rows = metric_table(report)
    if rows:
        lines.extend(["| " + " | ".join(rows[0]) + " |", "| --- " * len(rows[0]) + "|"])
        lines.extend("| " + " | ".join(row.values()) + " |" for row in rows)
    lines.extend(["", "### 模板对比与改进建议", ""])
    for i, result in enumerate(report.comparisons or ([report.comparison] if report.comparison else []), 1):
        lines.extend([f"#### 第 {i} 拍", ""])
        lines.extend(f"- {line}" for line in comparison_details(result))
        lines.append("")
    return lines


def _player_html(report, chart_name):
    rows = metric_table(report)
    table = ""
    if rows:
        table = "<tr>" + "".join(f"<th>{escape(k)}</th>" for k in rows[0]) + "</tr>"
        for row in rows:
            table += "<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row.values()) + "</tr>"
    details = []
    for i, result in enumerate(report.comparisons or ([report.comparison] if report.comparison else []), 1):
        items = "".join(f"<li>{escape(s)}</li>" for s in comparison_details(result))
        details.append(f"<article><h3>第 {i} 拍</h3><ul>{items}</ul></article>")
    summary = "".join(f"<p>{escape(s)}</p>" for s in _summary(report))
    return (summary + f'<h3>逐拍指标</h3><img src="{escape(chart_name)}" alt="动作指标">'
            f'<div><table>{table}</table></div><h3>模板对比与改进建议</h3>{"".join(details)}')


def _html(report):
    summary = "".join(f"<p>{escape(line)}</p>" for line in overview(report))
    sections = "".join(f"<h2>{title}</h2>{_player_html(player, chart)}"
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
<p>{escape(report.input_video)}　{video}</p>{summary}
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

    for index, player in enumerate(report.players or [report]):
        stem = f"player_{player.player_id}_metrics" if index else "metrics"
        chart, csv_file = output_dir / (stem+".png"), output_dir / (stem+".csv")
        _write_chart(player, chart)
        headers, rows = _metric_rows(player.metrics)
        headers += ["player_id", "raw_impact_frame", "impact_frame", "impact_source",
                    "speed_m_s", "spin"]
        for row, stroke in zip(rows, player.strokes):
            row.update(player_id=getattr(player, "player_id", 1),
                       raw_impact_frame=stroke.raw_impact_frame, impact_frame=stroke.impact_frame,
                       impact_source=stroke.impact_source)
            if report.ball:
                row.update(speed_m_s=report.ball.speed_m_s, spin=report.ball.spin)
        with csv_file.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=headers)
            writer.writeheader()
            writer.writerows(rows)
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
    if report.ball is not None:
        data["ball"]["diagnostics"]["detection_rate"] = report.ball.diagnostics.detection_rate
    json_path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    return files


__all__ = ["build_analysis_report", "export_report"]
