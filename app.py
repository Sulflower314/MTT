"""MTT 本地 Streamlit 界面。"""

from pathlib import Path
from uuid import uuid4

import cv2
import streamlit as st

from mtt.pipeline import analyze_video, demo
from mtt.reporting import LABELS, comparison_details, metric_table
from mtt.video import make_web_preview

CHOICES = {"自动匹配正反手": "auto", "内置正手攻": "forehand",
           "内置反手攻": "backhand", "上传参考视频": "video"}


def run_analysis(example, upload, choice, reference):
    folder = Path("out") / "streamlit" / uuid4().hex
    folder.mkdir(parents=True)
    if example:
        report = demo(folder)
    else:
        source = folder / "training.mp4"
        source.write_bytes(upload.getbuffer())
        ref = None
        if choice == "video":
            ref = folder / "reference.mp4"
            ref.write_bytes(reference.getbuffer())
            choice = "auto"
        report = analyze_video(source, folder, ref, template=choice)
    try:
        preview = make_web_preview(report.output_files["annotated_video"], folder / "preview.webm")
    except (OSError, RuntimeError, cv2.error):
        preview = None
    return report, preview


def show_result(report, preview):
    files = report.output_files
    st.subheader("合成演示结果" if report.metadata.get("mode") else "训练分析结果")
    for key in ("notice", "reference_notice"):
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
            st.caption(f"击球时刻约 {stroke.impact_frame/report.fps:.2f} 秒")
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


def main():
    st.set_page_config(page_title="MTT · 乒乓球动作分析", layout="wide")
    st.title("MTT · 乒乓球动作分析")
    st.caption("选择单人、全身入镜的训练片段。击球时刻由手腕速度估计，建议结合视频复看。")
    with st.sidebar:
        st.header("训练素材")
        upload = st.file_uploader("训练视频", type=["mp4"])
        choice = CHOICES[st.selectbox("对比方式", list(CHOICES))]
        reference = st.file_uploader("参考视频", type=["mp4"]) if choice == "video" else None
        analyze = st.button("开始分析", type="primary",
                            disabled=not upload or (choice == "video" and not reference))
        st.divider()
        example = st.button("运行合成演示")
        st.caption("演示使用内置合成数据，无需上传视频。")
    if analyze or example:
        st.session_state.pop("result", None)
        try:
            with st.spinner("正在分拍、对比并生成报告…"):
                st.session_state.result = run_analysis(example, upload, choice, reference)
        except (OSError, RuntimeError, ValueError, cv2.error) as exc:
            st.error(f"分析失败，请检查输入视频与本地模型。{exc}")
    if "result" in st.session_state:
        show_result(*st.session_state.result)
    elif not (analyze or example):
        st.info("从侧栏上传 MP4，或运行合成演示查看三拍正反手对比。")


if __name__ == "__main__":
    main()
