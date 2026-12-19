"""MTT 本地 Streamlit 界面。"""

from dataclasses import replace
import inspect
from math import ceil
from pathlib import Path
from uuid import uuid4

import altair as alt
import cv2
import streamlit as st

from mtt import video as video_tools
from mtt.pipeline import analyze_video, demo
from mtt.models import (
    ApiProviderConfig, ClipConfig, ComputeConfig, FrameSpan, ProgressUpdate, api_key_scope,
    default_compute_mode, skipped_idle_seconds,
)
from mtt.ball import TableConfig, ball_backend_names
from mtt.tracker import preview_players
from mtt.reporting import (
    LABELS, clip_overview, comparison_details, court_source_label, export_frame, metric_table, overview,
    rally_table, scene_table, technique_distribution_table, technique_name, technique_source_label,
)
from mtt.video import make_web_preview
from mtt.gpu_monitor import query_gpu_status

CHOICES = {"自动匹配正反手": "auto", "内置正手攻": "forehand",
           "内置反手攻": "backhand", "上传参考视频": "video"}


def _save_upload(upload, filename):
    uploads = st.session_state.setdefault("uploads", {})
    key = (filename, upload.file_id)
    if key not in uploads:
        folder = Path("out") / "streamlit" / uuid4().hex
        folder.mkdir(parents=True)
        source = folder / filename
        source.write_bytes(upload.getbuffer())
        uploads[key] = source
    return uploads[key]


def _progress_callback(label):
    """Create a Streamlit progress callback for pipeline ProgressUpdate values."""
    bar = st.progress(0.0, text=label)

    def update(value):
        if isinstance(value, ProgressUpdate):
            percent = value.percent
            stage = value.stage
            message = value.message
            current = value.current
            total = value.total
            fps = value.fps
            eta = value.eta_sec
        elif isinstance(value, dict):
            percent = value.get("percent", 0.0)
            stage = value.get("stage", label)
            message = value.get("message", "")
            current = value.get("current", 0)
            total = value.get("total", 0)
            fps = value.get("fps", 0.0)
            eta = value.get("eta_sec")
        else:
            return
        details = f"{current}/{total}" if total else ""
        if fps:
            details += f" · {float(fps):.1f} FPS"
        if eta is not None:
            details += f" · ETA {max(0.0, float(eta)):.1f}s"
        text = " ".join(part for part in (stage, message, details) if part)
        try:
            bar.progress(max(0.0, min(1.0, float(percent) / 100.0)), text=text or label)
        except Exception:
            # The pipeline may invoke callbacks from its worker thread during
            # Streamlit AppTest or a server-side run.  Progress is best effort
            # there because Streamlit elements require the script context.
            return

    return update


def _supports_progress(function):
    try:
        return "progress_callback" in inspect.signature(function).parameters
    except (TypeError, ValueError):
        return True


def run_analysis(example, source, choice, reference, config, options):
    folder = Path("out") / "streamlit" / uuid4().hex
    folder.mkdir(parents=True)
    callback = _progress_callback("开始分析")
    if example:
        kwargs = dict(options)
        if _supports_progress(demo):
            kwargs["progress_callback"] = callback
        report = demo(folder, **kwargs)
    else:
        kwargs = dict(compute_config=config, **options)
        if _supports_progress(analyze_video):
            kwargs["progress_callback"] = callback
        report = analyze_video(source, folder, reference, template="auto" if choice == "video" else choice,
                               **kwargs)
    try:
        annotated = report.output_files.get("annotated_video")
        encoder = str(report.metadata.get("video_encoder", "")).lower()
        if annotated and encoder in {"h264_nvenc", "libx264", "h264"}:
            preview = Path(annotated)
        else:
            preview = make_web_preview(annotated, folder / "preview.webm") if annotated else None
    except (OSError, RuntimeError, cv2.error):
        preview = None
    return report, preview


def show_result(report, preview):
    timeline_report = report
    files = report.output_files.copy()
    st.subheader("合成演示结果" if report.metadata.get("mode") else "训练分析结果")
    for line in overview(report):
        st.caption(line)
    if report.ball:
        d = report.ball.diagnostics
        with st.expander("球检测诊断"):
            st.write(f"实测 {d.detected_frames} / {d.total_frames} 帧 · 检出率 {d.detection_rate:.1%}"
                     f" · ROI 放大找回 {d.roi_recovered} 帧")
            st.dataframe([{"包络外": d.envelope_rejected, "静态热点": d.static_rejected,
                           "躯干与腿部": d.body_rejected, "动作无关": d.action_rejected}],
                         hide_index=True)
            st.caption("检出率仅统计主轨实测帧，不计插值。剔除按候选点计数，同帧可能有多个候选。")
    if report.ball and report.ball.points:
        with st.expander("球轨迹与过网高度"):
            st.scatter_chart([{"横坐标 px": p.x, "高度 px（相对台面）": report.ball.calibration["table_y"]-p.y,
                               "帧号": p.frame_index} for p in report.ball.points if not p.predicted],
                             x="横坐标 px", y="高度 px（相对台面）", color="帧号")
            if report.ball.crossings:
                st.dataframe(report.ball.crossings, hide_index=True)
    if report.players:
        choices = {f"{p.player_id} 号球员": p for p in report.players}
        report = choices[st.selectbox("查看球员", list(choices))]
        files.update(report.output_files)
        if report.coach:
            title = "AI 教练深度点评" if report.metadata.get("coach_source") == "api" else "本地规则建议"
            st.markdown(f"**{title}**")
            st.text(report.coach)
    for key in ("notice", "reference_notice", "coach_notice"):
        if key in report.metadata:
            st.warning(report.metadata[key])
    counts = st.columns(4)
    counts[0].metric("总拍数", len(report.strokes))
    for column, (key, label) in zip(counts[1:], LABELS.items()):
        column.metric(label, sum(s.label == key for s in report.strokes))

    player, review = st.columns([3, 2])
    seek_frame = 0
    with review:
        scene_id = rally_id = None
        if timeline_report.scenes:
            scene_id = st.selectbox("复盘机位", [None, *(s.scene_id for s in timeline_report.scenes)],
                                    format_func=lambda n: "全部机位" if n is None else f"机位 {n}")
        rallies = [r for r in timeline_report.rallies if scene_id is None or r.scene_id == scene_id]
        if rallies:
            rally_id = st.selectbox("复盘回合", [None, *(r.rally_id for r in rallies)],
                                    format_func=lambda n: "全部回合" if n is None else f"回合 {n}")
        indices = [i for i, s in enumerate(report.strokes)
                   if (scene_id is None or s.scene_id == scene_id) and (rally_id is None or s.rally_id == rally_id)]
        if rally_id is not None:
            segment = next(r for r in rallies if r.rally_id == rally_id)
            seek_frame = export_frame(timeline_report, segment.start_frame, segment) or 0
        elif scene_id is not None:
            scene = next(s for s in timeline_report.scenes if s.scene_id == scene_id)
            segment = next((r for r in rallies if r.export_start_sec is not None), None)
            first_frame = segment.start_frame if segment else scene.start_frame
            seek_frame = export_frame(timeline_report, first_frame, segment) or 0
        if indices:
            def shot_label(n):
                stroke = report.strokes[n]
                name = (LABELS.get(stroke.label, stroke.label)
                        if stroke.technique == "unknown" else technique_name(stroke))
                return f"第 {n+1} 拍 · {name}"

            i = st.selectbox("逐拍复盘", indices, format_func=shot_label)
            stroke = report.strokes[i]
            st.caption(f"{technique_name(stroke)} · {technique_source_label(stroke)}"
                       f" · 置信度 {stroke.technique_confidence:.0%}")
            if stroke.technique_evidence:
                st.text(f"判定依据　{stroke.technique_evidence}")
            if stroke.technique_advice:
                st.text(f"技术建议　{stroke.technique_advice}")
            method = "球路触拍校核" if stroke.impact_source == "ball_contact" else "采用腕速峰值"
            st.caption(f"{method} · 腕峰帧 {stroke.raw_impact_frame} → 击球帧 {stroke.impact_frame}"
                       f" · 原片 {stroke.impact_frame/report.fps:.3f} 秒")
            if timeline_report.clip_summary:
                start = export_frame(timeline_report, stroke.start_frame)
                impact = export_frame(timeline_report, stroke.impact_frame)
                if impact is not None:
                    seek_frame = impact if start is None else start
                    st.caption(f"导出击球 {impact/report.fps:.3f} 秒 · 帧 {impact}")
            result = report.comparisons[i] if i < len(report.comparisons) else None
            details = comparison_details(result)
            st.write(details[0])
            if result:
                split = 2 + len(result.phase_distances)
                for line in details[split:]:
                    st.write(line)
                with st.expander("关节与阶段误差"):
                    for line in details[1:split]:
                        st.write(line)
        elif scene_id is not None or rally_id is not None:
            st.caption("所选范围内没有该球员的拍次。")
    with player:
        if preview:
            is_h264 = str(report.metadata.get("video_encoder", "")).lower() in {"h264_nvenc", "libx264", "h264"}
            st.video(str(preview), format="video/mp4" if is_h264 else "video/webm",
                     start_time=seek_frame / timeline_report.fps)
        elif "annotated_video" in files:
            st.info("当前编码器无法生成网页预览，请下载标注视频。")
        if "annotated_video" in files:
            st.download_button("下载标注视频", Path(files["annotated_video"]).read_bytes(),
                               "annotated.mp4", "video/mp4")
    if indices:
        st.markdown("**技术细类分布**")
        st.dataframe(technique_distribution_table(report.strokes[i] for i in indices), hide_index=True)
    if report.metrics or report.strokes:
        if "chart" in files:
            st.image(files["chart"], width="stretch")
        rows = metric_table(report, timeline_report)
        st.dataframe([rows[i] for i in indices if i < len(rows)], hide_index=True)
        st.caption("腕速以归一化坐标/秒计，髋部起伏为画面高度比例。内置模板仅供练习参考。")
    if timeline_report.scenes or timeline_report.rallies:
        with st.expander("分析机位与回合"):
            if timeline_report.scenes:
                st.dataframe(scene_table(timeline_report.scenes), hide_index=True)
            if timeline_report.rallies:
                st.dataframe(rally_table(timeline_report.rallies), hide_index=True)
    if "html" in files:
        st.caption(f"分析结果保存在本机 {Path(files['html']).parent}")
    keys = [key for key in ("html", "markdown", "json", "csv", "chart") if key in files]
    if keys:
        for col, key in zip(st.columns(len(keys)), keys):
            path = Path(files[key])
            col.download_button(path.name, path.read_bytes(), file_name=path.name)


def _timecode(seconds):
    minutes, milliseconds = divmod(round(seconds * 1000), 60000)
    return f"{minutes:02d}:{milliseconds / 1000:06.3f}"


def _clip_settings(source, info):
    st.header("1. 原片与分析范围")
    if source and Path(source).exists():
        st.video(str(source), start_time=0)
    st.caption(f"{info.width} × {info.height} · {info.fps:.2f} FPS · {info.frame_count} 帧"
               f" · {_timecode(info.duration_sec)}")
    state = st.session_state
    prefix = source.parent.name
    range_key, start_key, end_key, error_key = (f"{prefix}-{name}" for name in ("range", "start", "end", "error"))

    def sync_times():
        start, end = state[range_key]
        state[start_key], state[end_key] = _timecode(start / info.fps), _timecode(end / info.fps)
        state.pop(error_key, None)

    def read_time(index, key):
        from mtt.rally import parse_timecode

        bounds = list(state[range_key])
        if state[key].strip() == _timecode(bounds[index] / info.fps):
            state.pop(error_key, None)
            return
        try:
            seconds = parse_timecode(state[key])
            if seconds > info.duration_sec:
                raise ValueError("时间超出视频时长")
            bounds[index] = ceil(seconds * info.fps - 1e-9)
            if not 0 <= bounds[0] < bounds[1] <= info.frame_count:
                raise ValueError("起点须早于终点，且范围内至少包含一帧")
        except ValueError as exc:
            state[error_key] = str(exc)
        else:
            state[range_key] = tuple(bounds)
            sync_times()

    if range_key not in state:
        state[range_key] = (0, info.frame_count)
        sync_times()
    start, end = st.slider("起止范围（原片帧，终点不包含）", 0, info.frame_count,
                           key=range_key, on_change=sync_times)
    cols = st.columns(2)
    for col, label, index, key in zip(cols, ("起点 MM:SS", "终点 MM:SS"), (0, 1), (start_key, end_key)):
        col.text_input(label, key=key, on_change=read_time, args=(index, key))
    cols = st.columns(3)
    preset = cols[0].selectbox("训练预设", ["doubles_training", "match", "solo_multiball"])
    skip = cols[1].selectbox("跳过模式", ["smart", "off", "fast"])
    export = cols[2].selectbox("导出模式", ["compact", "full"])
    primary = st.checkbox("仅主机位")
    detect = st.checkbox("检测镜头切换", value=True)
    crop_text = st.text_input("裁剪画布 x1,y1,x2,y2（留空为全画幅）", value="")
    crop_rect = None
    if crop_text.strip():
        try:
            crop_values = crop_text.replace("，", ",").split(",")
            if len(crop_values) != 4:
                raise ValueError
            crop_rect = tuple(int(round(float(value))) for value in crop_values)
        except ValueError:
            st.error("裁剪画布须填写 x1,y1,x2,y2 四个数字。")
            return None
    error = state.get(error_key) or ("请至少选择一帧。" if start >= end else None)
    if error:
        st.error(error)
        return None
    values = dict(start_sec=start / info.fps, end_sec=end / info.fps,
                  preset=preset, skip_mode=skip, export_mode=export, detect_scene_cuts=detect,
                  scene_mode="primary_only" if primary else "all_valid")
    if crop_rect is not None and "crop_rect" in ClipConfig.__dataclass_fields__:
        values["crop_rect"] = crop_rect
    return ClipConfig(**values)


def _scan_strip(result, rallies, span):
    rows = [{"条带": "机位", "编号": s.scene_id, "开始": s.start_sec, "结束": s.end_sec,
             "状态": "主机位" if s.is_primary else "其他机位"} for s in result.scenes]
    rows += [{"条带": "回合", "编号": r.rally_id, "开始": r.start_sec, "结束": r.end_sec,
              "状态": "保留" if r.selected else "跳过"} for r in rallies]
    axis = alt.X("开始:Q", title="原片时间（秒）", scale=alt.Scale(
        domain=[span.start_frame / result.video.fps, span.end_frame / result.video.fps], nice=False))
    bars = alt.Chart(alt.Data(values=rows)).mark_bar(stroke="white", strokeWidth=0.6).encode(
        x=axis, x2="结束:Q", y=alt.Y("条带:N", sort=["机位", "回合"], title=None),
        color=alt.Color("状态:N", scale=alt.Scale(domain=["主机位", "其他机位", "保留", "跳过"],
                                                range=["#186d8c", "#8a64b4", "#087f61", "#b45933"])),
        tooltip=["条带:N", "编号:O", "状态:N", "开始:Q", "结束:Q"],
    )
    cuts = [{"开始": s.start_sec} for s in result.scenes[1:]]
    switches = alt.Chart(alt.Data(values=cuts)).mark_rule(strokeDash=[3, 3], color="#313b48").encode(x=axis)
    st.altair_chart((bars + switches).properties(height=84), width="stretch")


def _show_scan(result, config, token):
    span = config.frame_span(result.video)
    fps = result.video.fps
    primary = {s.scene_id for s in result.scenes if s.is_primary}
    selections = st.session_state.setdefault("rally_selections", {}).setdefault(token, {})
    selected = []
    effective = []
    export_offset = 0
    if result.rallies:
        with st.expander("选择分析回合"):
            for r in result.rallies:
                allowed = config.scene_mode == "all_valid" or r.scene_id in primary
                action = "保留" if r.selected else "恢复"
                choice = st.checkbox(f"{action}回合 {r.rally_id} · {_timecode(r.start_sec)} → {_timecode(r.end_sec)}",
                                     value=allowed and selections.get(r.rally_id, r.selected),
                                     key=f"keep-{token}-{r.rally_id}-{allowed}", disabled=not allowed)
                if allowed:
                    selections[r.rally_id] = choice
                if choice and allowed:
                    selected.append(r.rally_id)
    selected_ids = set(selected)
    for rally in result.rallies:
        keep = rally.rally_id in selected_ids
        start = end = None
        if config.export_mode == "full":
            start, end = rally.start_sec, rally.end_sec
        elif keep:
            start = export_offset / fps
            export_offset += rally.end_frame - rally.start_frame
            end = export_offset / fps
        reason = rally.reason
        if config.scene_mode == "primary_only" and rally.scene_id not in primary:
            reason = "仅保留主机位"
        elif keep != rally.selected:
            reason = "手动恢复" if keep else "手动取消"
            if rally.reason:
                reason += f" · {rally.reason}"
        effective.append(replace(rally, selected=keep, reason=reason,
                                 export_start_sec=start, export_end_sec=end))
    kept = sum(r.end_frame - r.start_frame for r in effective if r.selected)
    summary = dict(kept_ratio=kept / len(span), skipped_idle_sec=skipped_idle_seconds(effective, fps))
    for line in clip_overview(summary):
        st.caption(line)
    for warning in result.warnings:
        st.warning(warning)
    if result.scenes or effective:
        _scan_strip(result, effective, span)
    if result.scenes:
        st.dataframe(scene_table(result.scenes, effective), hide_index=True)
    if effective:
        st.dataframe(rally_table(effective), hide_index=True)
    return tuple(selected)


def configure_court(config):
    with st.expander("球台与球网校正"):
        roi_text = st.text_input("台面范围（左、上、右、下）", placeholder="120,287,520,306")
        st.caption("使用原片像素坐标，留空自动识别。")
        net_x = st.number_input("球网横坐标", min_value=0, value=None)
        net_y = st.number_input("网顶纵坐标", min_value=0, value=None)
        table_y = st.number_input("台面纵坐标", min_value=0, value=None)
    try:
        roi = tuple(map(float, roi_text.replace("，", ",").split(","))) if roi_text.strip() else None
        config = replace(config, court_roi=roi)
    except ValueError:
        st.error("请用逗号分隔台面左上、右下四个像素坐标。")
        return None
    return config, TableConfig(net_x, net_y, table_y)


def _show_preview(source, result, clip, config, table, token, recommend, password):
    span = clip.frame_span(result.video)
    first, last, fps = span.start_frame, span.end_frame - 1, result.video.fps
    scenes = {s.scene_id: s for s in result.scenes}
    state = st.session_state
    frame_key, time_key, scene_key, error_key = (f"preview-{token}-{name}"
                                                 for name in ("frame", "time", "scene", "error"))

    def set_frame(frame):
        frame = min(last, max(first, frame))
        state[frame_key] = frame
        state[time_key] = _timecode(frame / fps)
        state[scene_key] = next((s.scene_id for s in scenes.values() if s.start_frame <= frame < s.end_frame),
                                next(iter(scenes), 1))
        state.pop(error_key, None)

    def jump():
        from mtt.rally import parse_timecode

        try:
            frame = round(parse_timecode(state[time_key]) * fps)
            if not first <= frame <= last:
                raise ValueError("预览时间超出分析范围")
        except ValueError as exc:
            state[error_key] = str(exc)
        else:
            set_frame(frame)

    def switch_scene():
        scene = scenes[state[scene_key]]
        set_frame(min(scene.end_frame - 1, max(scene.start_frame, scene.representative_frame)))

    if recommend or frame_key not in state:
        set_frame(result.recommended_preview_frame)
    frame = state[frame_key]
    if scenes:
        st.selectbox("预览机位", list(scenes), format_func=lambda n: f"机位 {n}",
                     key=scene_key, on_change=switch_scene)
    if first != last:
        st.slider("预览时间轴（按原片帧）", first, last, key=frame_key,
                  on_change=lambda: set_frame(state[frame_key]))
    st.text_input("跳转原片时间 MM:SS", key=time_key, on_change=jump)
    cols = st.columns(4)
    second = max(1, round(fps))
    for col, label, shift in zip(cols, ("−1 秒", "−1 帧", "+1 帧", "+1 秒"), (-second, -1, 1, second)):
        col.button(label, key=f"step-{token}-{shift}-{label}", on_click=set_frame, args=(frame + shift,))
    if error_key in state:
        st.error(state[error_key])
    scene = scenes.get(state[scene_key])
    st.caption(f"原片 {_timecode(frame / fps)} · 第 {frame} 帧")
    if scene and scene.identity_ambiguous:
        st.warning(f"机位 {scene.scene_id} 的球员身份待确认，请核对预览编号。")

    scene_span = FrameSpan(scene.start_frame, scene.end_frame) if scene else span
    preview_config = replace(config, enable_api_calibration=False, enable_api_stroke_refiner=False,
                             enable_api_coach=False)
    signature = (source, frame, state[scene_key], scene_span, preview_config, table)
    manual = config.court_roi is not None or any(value is not None for value in vars(table).values())
    no_vision = not config.api.supports_vision
    if manual:
        cal_help = "清除手动台面与球网参数后可使用 API 标定。"
    elif no_vision:
        cal_help = "当前所选模型仅支持纯文本，无法进行看图标定；请切换支持多模态图像的模型。"
    else:
        cal_help = "优先标定当前帧，可发送同机位的相邻帧校验。"
    request = st.button("用 API 标定当前帧台桌与球员", disabled=manual or no_vision, help=cal_help)
    if request:
        from mtt.api_calibration import calibrate_scene

        with st.spinner("正在用 API 标定当前帧…"), api_key_scope(password):
            calibration = calibrate_scene(source, scene_span, config, scene_id=state[scene_key], anchor_frame=frame)
        if calibration.anchor is not None:
            state.preview_cache = (signature, calibration.anchor, uuid4().hex)
        else:
            st.warning(calibration.reason or "API 未能标定当前帧。")

    cached = state.get("preview_cache")
    if cached is None or cached[0] != signature:
        try:
            with st.spinner("正在识别当前帧的台网与球员…"):
                preview_kwargs = dict(frame_index=frame, scene_id=state[scene_key],
                                      frame_span=scene_span, config=config, table=table)
                if getattr(clip, "crop_rect", None) is not None:
                    preview_kwargs["crop_rect"] = clip.crop_rect
                try:
                    anchor = preview_players(source, **preview_kwargs)
                except TypeError as exc:
                    if "crop_rect" not in str(exc):
                        raise
                    preview_kwargs.pop("crop_rect", None)
                    anchor = preview_players(source, **preview_kwargs)
        except (OSError, RuntimeError, ValueError, cv2.error) as exc:
            st.warning(f"台网与球员预览失败，{exc}")
            return frame, None, ()
        cached = state.preview_cache = (signature, anchor, uuid4().hex)
    _, anchor, revision = cached
    image, ids, court = anchor
    st.image(image, channels="BGR", width="stretch")
    st.caption(f"{court_source_label(court)} · 台网置信度 {court.confidence:.0%}")
    if anchor.frame_index != frame:
        st.caption(f"标注来自原片 {_timecode(anchor.frame_index / fps)} · 第 {anchor.frame_index} 帧")
    if court.table_bbox:
        st.caption("台面范围 " + ", ".join(str(round(n)) for n in court.table_bbox))
    if anchor.handedness:
        hands = {"left": "左手", "right": "右手", "unknown": "未知"}
        st.caption("持拍手 · " + "、".join(f"{n} 号 {hands.get(hand, hand)}"
                                        for n, hand in anchor.handedness.items()))
    chosen = st.multiselect("锁定当前帧球员编号（留空自动选人）", [str(n) for n in ids],
                            max_selections=config.max_players, key=f"players-{revision}")
    if not ids:
        st.warning("当前帧未检出球员。可跳到其他帧，或由分析自动筛选。")
    return frame, anchor, tuple(map(int, chosen))


def _prepare_video(source, config, options, analyze, password):
    from mtt.rally import scan_video_segments

    state = st.session_state
    videos = state.setdefault("video_info", {})
    if source not in videos:
        videos[source] = video_tools.probe_video(source)
    clip = _clip_settings(source, videos[source])
    st.header("2. 扫描机位与回合")
    scan = st.button("一键扫描", disabled=clip is None)
    recommend = st.button("预览推荐帧", disabled=clip is None)
    if clip is None:
        return None
    caches = state.setdefault("scans", {})
    scan_config = replace(clip, export_mode="compact", scene_mode="all_valid")
    key = (source, scan_config)
    if key not in caches and (scan or analyze or recommend):
        callback = _progress_callback("正在扫描镜头切换与回合…")
        with st.spinner("正在扫描镜头切换与回合…"):
            scan_kwargs = {"clip_config": scan_config}
            if _supports_progress(scan_video_segments):
                scan_kwargs["progress_callback"] = callback
            caches[key] = (scan_video_segments(source, **scan_kwargs), uuid4().hex)
    if key not in caches:
        st.caption("扫描后可查看跳过段、恢复回合并预览推荐帧。")
        return None
    result, token = caches[key]
    selected = _show_scan(result, clip, token)
    st.header("3. 预览与选人")
    calibration = configure_court(config)
    if calibration is None:
        return None
    config, table = calibration
    frame, anchor, ids = _show_preview(source, result, clip, config, table, token, recommend, password)
    if ids:
        config = replace(config, preview_ids=ids)
        options["target_players"] = "all"
    options.update(table=table, clip_config=replace(clip, preview_sec=frame / result.video.fps,
                                                    selected_rallies=selected),
                   scan_result=result, preview_anchor=anchor)
    return config


def _api_settings(mode):
    with st.expander("API 智能增强"):
        presets = {
            "OpenAI 通用": "openai",
            "Sub2API (GPT)": "sub2api",
            "DeepSeek": "deepseek",
            "自定义": "custom",
        }
        name = presets[st.selectbox("API 提供商", list(presets))]
        preset = ApiProviderConfig(provider=name)
        url_placeholder = "留空自动读取 SUB2API_BASE_URL 或本机配置" if name == "sub2api" else ""
        url = st.text_input("API Base URL", value=preset.base_url, placeholder=url_placeholder,
                            key=f"api-url-{name}")
        model_key = f"api-model-{name}"
        model = st.text_input("API Model", value=preset.model, key=model_key)
        env = st.text_input("API Key 环境变量名", value=preset.api_key_env, key=f"api-env-{name}")
        modes = {"自动判断": None, "仅文本": False, "支持图片": True}
        vision = modes[st.selectbox("模型图像能力", list(modes), key=f"vision-{name}")]
        provider = ApiProviderConfig(provider=name, base_url=url, model=model, api_key_env=env,
                                     vision_capable=vision)
        password = st.text_input("API Key", type="password", key=f"api-password-{hash((name, provider.base_url))}",
                                 help="临时密钥仅用于当前网页会话。留空时读取指定的环境变量。")
        probe_state_key = f"api-probe-result-{name}"
        picked_model_key = f"api-picked-model-{name}"
        if st.button("测试连接并获取模型列表", key=f"api-probe-btn-{name}"):
            from mtt.api_calibration import probe_api_provider

            with api_key_scope(password):
                st.session_state[probe_state_key] = probe_api_provider(provider)
        probe_res = st.session_state.get(probe_state_key)
        if probe_res:
            if probe_res.get("connected"):
                models_list = list(probe_res.get("models") or [])
                local_note = " · 已识别本机配置" if (probe_res.get("local_config_detected") and not url.strip()) else ""
                st.success(f"连接成功 · {probe_res.get('latency_ms', 0):.0f} ms · "
                           f"获取到 {len(models_list)} 个模型{local_note}")
                if models_list:
                    options_list = ([model, *models_list]
                                    if model and model not in models_list else models_list)
                    default_idx = options_list.index(model) if model in options_list else 0

                    def _sync_picked_model(mk=model_key, pk=picked_model_key):
                        chosen = st.session_state.get(pk, "")
                        if chosen:
                            st.session_state[mk] = chosen

                    picked = st.selectbox("选择已获取的模型", options_list, index=default_idx,
                                          key=picked_model_key, on_change=_sync_picked_model)
                    if picked and picked != provider.model:
                        provider = ApiProviderConfig(provider=name, base_url=url, model=picked,
                                                     api_key_env=env, vision_capable=vision)
            else:
                st.error(probe_res.get("error") or "API 连接测试失败。")

        probe_vision = None
        if probe_res and probe_res.get("connected") and vision is None:
            caps = probe_res.get("model_capabilities") or {}
            if provider.model in caps and isinstance(caps[provider.model].get("vision"), bool):
                probe_vision = caps[provider.model]["vision"]
            elif (probe_res.get("selected_model") == provider.model
                  and isinstance(probe_res.get("supports_vision"), bool)):
                probe_vision = probe_res["supports_vision"]
        vision_ok = probe_vision if probe_vision is not None else provider.supports_vision
        if not vision_ok and provider.supports_vision:
            provider = replace(provider, vision_capable=False)
        if not vision_ok:
            warning_msg = (
                (probe_res.get("vision_warning") if probe_res else None)
                or "当前模型仅支持纯文本（无多模态图片输入），无法解锁「API 关键帧台桌与球员看图标定」"
                   "和「多拍画面三联图视觉技术精判」；台桌与球员将自动由本地识别，"
                   "API 仅用于技术数值复核与教练点评。"
            )
            st.warning(warning_msg)

        cal_key = f"api-calibrate-{name}"
        if not vision_ok:
            st.session_state[cal_key] = False
        calibrate = st.checkbox("API 关键帧标定球桌与球员", value=False, key=cal_key,
                                disabled=not vision_ok)
        if not vision_ok:
            calibrate = False
        strokes = st.checkbox("API 细粒度技术识别")
        st.caption("视觉标定发送少量完整画面，视觉精判发送球员裁剪图。仅文本模式只发送结构化特征。")
        coach_allowed = mode in ("api", "hybrid")
        coach = st.checkbox("启用云端教练点评", value=True, disabled=not coach_allowed,
                            help="适用于 API 和混合计算模式。")
    return password, dict(api_provider=provider, enable_api_calibration=calibrate,
                          enable_api_stroke_refiner=strokes, enable_api_coach=coach and coach_allowed)


def main():
    st.set_page_config(page_title="MTT · 乒乓球动作分析", layout="wide")
    st.title("MTT · 乒乓球动作分析")
    with st.sidebar:
        modes = {"CPU": "cpu", "GPU": "gpu", "API": "api", "混合": "hybrid"}
        default_mode = default_compute_mode()
        mode_names = list(modes)
        default_index = [value for value in modes.values()].index(default_mode) if default_mode in modes.values() else 0
        mode = modes[st.selectbox("计算模式", mode_names, index=default_index)]
        try:
            gpu_status = query_gpu_status()
            gpu_info = gpu_status.get("gpu", {})
            if gpu_status.get("cuda_available") and gpu_info.get("name"):
                st.caption(f"GPU {gpu_info['name']} · 利用率 {gpu_info.get('gpu_util', 0):.0f}% · "
                           f"显存 {gpu_info.get('memory_used_mb', 0):.0f}/{gpu_info.get('memory_total_mb', 0):.0f} MB")
            else:
                st.caption("GPU 未检测到，当前使用 CPU 模式")
        except Exception as exc:
            st.caption(f"GPU 状态不可用: {exc}")
        with st.expander("高级性能"):
            gpu = mode in ("gpu", "hybrid")
            batch_size = st.number_input("Batch 大小", 1, 64, 16, disabled=not gpu)
            fp16 = st.checkbox("FP16 半精度", value=True, disabled=not gpu)
            pipeline = st.checkbox("CPU/GPU 并行流水线", value=True)
            weights = st.text_input("本地 YOLO Pose 权重路径", placeholder="models/yolo11l-pose.pt",
                                    disabled=not gpu)
            ball_backend = st.selectbox("球检测后端", ["auto", *ball_backend_names()], disabled=not gpu)
            ball_weights = st.text_input("球检测权重路径", placeholder="本地 .pt 或 .onnx",
                                         disabled=not gpu or ball_backend == "motion_cpu")
            st.caption("GPU 自动模式优先使用 models/tt_ball_yolo.pt。")
        with st.expander("识别精度"):
            max_players = st.number_input("最多锁定人数", 1, 4, 2)
            smooth = st.checkbox("One Euro 关键点防抖", value=True)
            refine = st.checkbox("裁切精修 33 点（额外耗时）")
            zoom = st.checkbox("预测区域放大重检", value=True, disabled=not gpu)
            pose_size = st.number_input("姿态推理尺寸", 32, 3072, 960, 32, disabled=not gpu)
            pose_conf = st.slider("姿态置信度", 0., 1., .35, disabled=not gpu)
            ball_size = st.number_input("球推理尺寸", 32, 3072, 1280, 32, disabled=not gpu)
            ball_conf = st.slider("球置信度", 0., 1., .15, disabled=not gpu)
        password, api_options = _api_settings(mode)
        # Keep the Streamlit workflow compatible with all registered local
        # backends.  Users can still select GPU mode and supply GPU weights,
        # while a missing local model uses the CPU backend safely.
        default_weights = Path("models") / "yolo11l-pose.pt"
        pose_device = ("gpu" if mode in ("gpu", "hybrid")
                       and (weights.strip() or default_weights.is_file()) else "cpu")
        config = ComputeConfig(mode=mode, pose_device=pose_device, gpu_weights=weights.strip() or None,
                               pose_imgsz=pose_size, pose_conf=pose_conf, ball_imgsz=ball_size,
                               ball_conf=ball_conf, max_players=max_players, smooth_landmarks=smooth,
                               refine_pose=refine, ball_roi_zoom=zoom,
                               batch_size=batch_size, use_fp16=fp16, use_pipeline=pipeline,
                               ball_backend=ball_backend if gpu else "auto", ball_weights=ball_weights.strip() or None,
                               **api_options)
        targets = {"全部": "all", "1 号": "1", "2 号": "2"}
        options = dict(target_players=targets[st.selectbox("目标球员", list(targets))],
                       track_ball=st.checkbox("球追踪", value=True),
                       enable_reid=st.checkbox("外观防串号", value=True,
                                              help="V3 默认锁定上下装颜色，旧接口额外启用外观辅助。"))
        st.header("训练素材")
        upload = st.file_uploader("训练视频", type=["mp4"])
        choice = CHOICES[st.selectbox("对比方式", list(CHOICES))]
        reference = st.file_uploader("参考视频", type=["mp4"]) if choice == "video" else None
        st.divider()
        st.caption("演示使用离线双人合成姿态，沿用选人和追踪开关。")
    actions = st.columns([1, 1, 5])
    analyze = actions[0].button("开始分析", type="primary",
                                disabled=not upload or (choice == "video" and not reference))
    example = actions[1].button("运行合成演示")
    source = None
    try:
        if upload and not example:
            source = _save_upload(upload, "training.mp4")
            config = _prepare_video(source, config, options, analyze, password)
            st.header("4. 分析与复盘")
            if "result" not in st.session_state and not analyze:
                st.caption("选择「开始分析」生成标注视频和逐拍报告。")
        if example or (analyze and config is not None):
            ref = _save_upload(reference, "reference.mp4") if reference and not example else None
            with st.spinner("正在分拍、对比并生成报告…"), api_key_scope(password):
                st.session_state.result = run_analysis(example, source, choice, ref, config, options)
                st.session_state.result_source = source
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        st.error(f"处理失败，{exc}")
    if "result" in st.session_state and st.session_state.get("result_source") == source:
        show_result(*st.session_state.result)
    elif not (upload or analyze or example):
        st.info("从侧栏上传 MP4，或运行合成演示查看双人对练。")


if __name__ == "__main__":
    main()
