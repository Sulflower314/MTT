"""MTT 本地 Streamlit 界面。"""

from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import cv2
import streamlit as st

from mtt.pipeline import analyze_video, demo
from mtt.models import ComputeConfig
from mtt.ball import TableConfig, ball_backend_names
from mtt.tracker import preview_players
from mtt.reporting import LABELS, comparison_details, metric_table, overview
from mtt.video import make_web_preview

CHOICES = {"自动匹配正反手": "auto", "内置正手攻": "forehand",
           "内置反手攻": "backhand", "上传参考视频": "video"}


def run_analysis(example, upload, choice, reference, config, options):
    folder = Path("out") / "streamlit" / uuid4().hex
    folder.mkdir(parents=True)
    if example:
        report = demo(folder, **options)
    else:
        source = folder / "training.mp4"
        source.write_bytes(upload.getbuffer())
        ref = None
        if choice == "video":
            ref = folder / "reference.mp4"
            ref.write_bytes(reference.getbuffer())
            choice = "auto"
        report = analyze_video(source, folder, ref, template=choice, compute_config=config, **options)
    try:
        preview = make_web_preview(report.output_files["annotated_video"], folder / "preview.webm")
    except (OSError, RuntimeError, cv2.error):
        preview = None
    return report, preview


def show_result(report, preview):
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
        st.markdown("**AI 教练深度点评**" if report.metadata["coach_source"] == "api" else "**本地规则建议**")
        st.text(report.coach)
    for key in ("notice", "reference_notice", "coach_notice"):
        if key in report.metadata:
            st.warning(report.metadata[key])
    counts = st.columns(4)
    counts[0].metric("总拍数", len(report.strokes))
    for column, (key, label) in zip(counts[1:], LABELS.items()):
        column.metric(label, sum(s.label == key for s in report.strokes))

    player, review = st.columns([3, 2])
    with player:
        if preview:
            st.video(str(preview), format="video/webm")
        else:
            st.info("当前编码器无法生成网页预览，请下载标注视频。")
        st.download_button("下载标注视频", Path(files["annotated_video"]).read_bytes(),
                           "annotated.mp4", "video/mp4")
    with review:
        if report.strokes:
            i = st.selectbox("逐拍复盘", range(len(report.strokes)),
                             format_func=lambda n: f"第 {n+1} 拍 · {LABELS[report.strokes[n].label]}")
            stroke = report.strokes[i]
            method = "球路触拍校核" if stroke.impact_source == "ball_contact" else "采用腕速峰值"
            st.caption(f"{method} · 腕峰帧 {stroke.raw_impact_frame} → 击球帧 {stroke.impact_frame}"
                       f" · {stroke.impact_frame/report.fps:.2f} 秒")
            result = report.comparisons[i]
            details = comparison_details(result)
            st.write(details[0])
            if result:
                split = 2 + len(result.phase_distances)
                for line in details[split:]:
                    st.write(line)
                with st.expander("关节与阶段误差"):
                    for line in details[1:split]:
                        st.write(line)
    if report.metrics:
        st.image(files["chart"], width="stretch")
        st.dataframe(metric_table(report), hide_index=True)
        st.caption("腕速以归一化坐标/秒计，髋部起伏为画面高度比例。内置模板仅供练习参考。")
    st.caption(f"原视频和结果保存在本机 {Path(files['html']).parent}")
    for col, key in zip(st.columns(5), ("html", "markdown", "json", "csv", "chart")):
        path = Path(files[key])
        col.download_button(path.name, path.read_bytes(), file_name=path.name)


def configure_court(upload, config, options):
    with st.expander("球台与球网校正"):
        roi_text = st.text_input("台面范围（左、上、右、下）", placeholder="120,287,520,306")
        st.caption("均为原视频像素，留空自动识别。修改后可重新预览。")
        net_x = st.number_input("球网横坐标", min_value=0, value=None)
        net_y = st.number_input("网顶纵坐标", min_value=0, value=None)
        table_y = st.number_input("台面纵坐标", min_value=0, value=None)
    try:
        roi = tuple(map(float, roi_text.replace("，", ",").split(","))) if roi_text.strip() else None
        config = replace(config, court_roi=roi)
    except ValueError:
        st.error("请用逗号分隔台面左上、右下四个像素坐标。")
        return None
    table = TableConfig(net_x, net_y, table_y)
    options["table"] = table
    signature = (upload.file_id, config, table)
    if st.session_state.get("court_key") != signature:
        st.session_state.pop("court_preview", None)
        st.session_state.pop("player_selection", None)
        st.session_state.court_key = signature
    if st.sidebar.button("预览首帧台网与球员"):
        source = Path("out") / "streamlit" / f"preview-{uuid4().hex}.mp4"
        source.parent.mkdir(parents=True, exist_ok=True)
        try:
            source.write_bytes(upload.getbuffer())
            with st.spinner("正在采样台面并识别首帧球员…"):
                st.session_state.court_preview = preview_players(source, config=config, table=table)
        except (OSError, RuntimeError, ValueError, cv2.error) as exc:
            st.error(f"预览失败，{exc}")
        finally:
            source.unlink(missing_ok=True)
    if "court_preview" in st.session_state:
        image, ids, court = st.session_state.court_preview
        st.image(image, channels="BGR", width="stretch")
        st.caption(f"原图 {court.width} × {court.height} · 台网置信度 {court.confidence:.0%}")
        if court.table_bbox:
            st.caption("台面范围 " + ", ".join(str(round(n)) for n in court.table_bbox))
        chosen = st.multiselect("锁定首帧编号（留空自动选人）", [str(n) for n in ids],
                                max_selections=config.max_players, key="player_selection")
        if chosen:
            config = replace(config, preview_ids=tuple(map(int, chosen)))
            options["target_players"] = "all"
            st.caption("已按首帧编号选人，目标球员筛选暂不生效。")
        elif not ids:
            st.warning("首帧未检出球员，开始分析后将从全片自动筛选。")
    return config


def main():
    st.set_page_config(page_title="MTT · 乒乓球动作分析", layout="wide")
    st.title("MTT · 乒乓球动作分析")
    st.caption("建议固定侧面机位，让全身、持拍手和球台清晰入镜。球员按初始位置从左到右编号。")
    with st.sidebar:
        modes = {"CPU": "cpu", "GPU": "gpu", "API": "api", "混合": "hybrid"}
        mode = modes[st.selectbox("计算模式", list(modes))]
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
        cloud = False
        if mode in ("api", "hybrid"):
            cloud = st.checkbox("启用云端教练点评", value=True)
            st.caption("读取 OPENAI_API_KEY，仅发送逐拍指标、误差和球路摘要。")
        config = ComputeConfig(mode=mode, gpu_weights=weights.strip() or None, enable_api_coach=cloud,
                               pose_imgsz=pose_size, pose_conf=pose_conf, ball_imgsz=ball_size,
                               ball_conf=ball_conf, max_players=max_players, smooth_landmarks=smooth,
                               refine_pose=refine, ball_roi_zoom=zoom,
                               batch_size=batch_size, use_fp16=fp16, use_pipeline=pipeline,
                               ball_backend=ball_backend if gpu else "auto", ball_weights=ball_weights.strip() or None)
        targets = {"全部": "all", "1 号": "1", "2 号": "2"}
        options = dict(target_players=targets[st.selectbox("目标球员", list(targets))],
                       track_ball=st.checkbox("球追踪", value=True),
                       enable_reid=st.checkbox("外观防串号", value=True,
                                              help="V3 默认锁定上下装颜色，旧接口额外启用外观辅助。"))
        st.header("训练素材")
        upload = st.file_uploader("训练视频", type=["mp4"])
        choice = CHOICES[st.selectbox("对比方式", list(CHOICES))]
        reference = st.file_uploader("参考视频", type=["mp4"]) if choice == "video" else None
        analyze = st.button("开始分析", type="primary",
                            disabled=not upload or (choice == "video" and not reference))
        st.divider()
        example = st.button("运行合成演示")
        st.caption("演示使用离线双人合成姿态，沿用选人和追踪开关。")
    if upload and not example:
        config = configure_court(upload, config, options)
        if config is None:
            return
    if analyze or example:
        st.session_state.pop("result", None)
        try:
            with st.spinner("正在分拍、对比并生成报告…"):
                st.session_state.result = run_analysis(example, upload, choice, reference, config, options)
        except (OSError, RuntimeError, ValueError, cv2.error) as exc:
            st.error(f"分析失败，请检查输入视频与本地模型。{exc}")
    if "result" in st.session_state:
        show_result(*st.session_state.result)
    elif not (analyze or example):
        st.info("从侧栏上传 MP4，或运行合成演示查看双人对练。")


if __name__ == "__main__":
    main()
