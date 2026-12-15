# MTT 架构设计

## 1. 目录与边界

```text
mtt/
  __init__.py          公共导出与版本
  models.py            公共数据结构、MediaPipe 关键点常量
  pose.py              姿态后端与姿态序列提取
  video.py             视频读写、合成视频、骨架叠加
  segmentation.py      手腕速度分拍与动作分类
  metrics.py            生物力学指标
  comparison.py         DTW、模板与中文建议
  reporting.py           图表、HTML、Markdown、JSON、CSV
  pipeline.py            端到端分析编排
  __main__.py            CLI
app.py                  Streamlit 界面
tests/                   合成数据单元测试与端到端测试
models/pose_landmarker_full.task
```

各模块通过 `models.py` 的数据结构交互。视频和姿态后端由 `pose.py`、`video.py` 负责，分拍和分类由 `segmentation.py` 负责，指标及模板比较由 `metrics.py`、`comparison.py` 负责，输出由 `reporting.py` 负责。`pipeline.py` 只做编排，避免业务逻辑散落在 CLI 或 UI 中。

## 2. 统一关键点标准

内部统一采用 MediaPipe Pose Landmarker 的 33 点顺序，坐标使用归一化 `x/y/z`，可选 `visibility`。核心点如下，索引与 MediaPipe 官方顺序保持一致。

| 索引 | 名称 | 用途 |
|---:|---|---|
| 0 | nose | 头部参考 |
| 11/12 | left_shoulder / right_shoulder | 肩线、肩髋扭转 |
| 13/14 | left_elbow / right_elbow | 肘角 |
| 15/16 | left_wrist / right_wrist | 分拍、手腕速度 |
| 23/24 | left_hip / right_hip | 髋线、重心 |
| 25/26 | left_knee / right_knee | 膝角 |
| 27/28 | left_ankle / right_ankle | 下肢辅助 |
| 29/30 | left_heel / right_heel | 足部辅助 |
| 31/32 | left_foot_index / right_foot_index | 足部辅助 |

完整映射由 `MEDIAPIPE_LANDMARK_NAMES` 提供。YOLO-pose 等后端必须在适配器内映射到这 33 个位置，并返回相同的数据结构。后端注册接口为 `register_pose_backend(name, factory)`，默认名为 `mediapipe`。

## 3. 核心数据结构

- `Landmark`: 单个关键点的 `x/y/z/visibility`。
- `PoseFrame`: 一帧关键点、帧号、时间戳、图像尺寸。
- `PoseSequence`: 帧率、图像尺寸与 `PoseFrame` 列表。
- `Stroke`: 一拍的起止帧、击球帧、引拍/击球/随挥阶段和分类标签。
- `StrokeMetrics`: 一拍的肘角、肩髋扭转角、手腕峰值速度、引拍到击球时长、重心起伏、膝角等指标。
- `ComparisonResult`: 总 DTW 距离、每个关节或特征的距离、对齐路径和建议。
- `AnalysisReport`: 输入信息、`PoseSequence` 摘要、`Stroke` 列表、指标列表、比较结果和输出文件。

数据结构使用 dataclass，支持 JSON 序列化辅助函数，角度单位为度，速度单位为归一化坐标/秒，时长单位为秒。

帧号从 0 开始，与列表下标相同。时间戳采用秒，只有传入姿态后端时换算为严格递增的整数毫秒。未检测到人体时保留空关键点列表。可见度低于 0.5 或坐标非有限的点按缺失处理。某特征有效样本不足 70% 时，指标记为 `null` 并从 DTW 中排除，其他短缺口用线性插值补齐。

`Stroke.active_side` 记录持拍侧，独立于正反手标签。阶段 `backswing`、`impact`、`follow_through` 是互不重叠的闭区间，击球阶段只占峰值帧。规则分类没有校准过概率，`confidence` 留空。

`AnalysisReport.comparisons` 与逐拍指标一一对应，无匹配时该项为 `null`。`comparison` 汇总可比拍的平均距离和去重建议。逐拍 `alignment_path` 使用片段内从 0 开始的相对下标，`phase_distances` 以学员阶段归组，保留各特征原始单位。参考视频取首个同类动作，自动模板仅匹配正手攻与反手攻。

## 4. 接口契约

### `pose.py`

`PoseBackend` 提供 `estimate(frame_bgr, timestamp_ms) -> Optional[PoseFrame]` 与 `close() -> None`。`MediaPipePoseBackend(model_path, min_pose_detection_confidence=0.5, ...)` 使用 `mediapipe.tasks.python.vision.PoseLandmarker` 和 `models/pose_landmarker_full.task`，不得调用已移除的 `mp.solutions`。`extract_pose_sequence(video_path, backend="mediapipe", ...) -> PoseSequence`。

### `video.py`

`read_video(path) -> iterator[(frame_index, timestamp, frame)]`，`write_annotated_video(input_path, output_path, sequence, strokes) -> Path`，`make_synthetic_video(path, sequence, ...) -> Path`。输入输出失败时抛出清晰的 `RuntimeError`。

### `segmentation.py`

`segment_strokes(sequence, config=None) -> list[Stroke]`，按主手腕速度峰值检测候选击球点，并用局部窗口标出引拍、击球、随挥。`classify_stroke(sequence, stroke) -> str` 返回 `forehand`、`backhand` 或 `other`。`StrokeClassifier` 预留轻量模型替换接口。

### `metrics.py` 与 `comparison.py`

`compute_stroke_metrics(sequence, stroke) -> StrokeMetrics`。`dtw_compare(stroke_features, reference_features) -> ComparisonResult`。`load_builtin_template(label) -> dict`，`generate_suggestions(metrics, comparison) -> list[str]`。

### `reporting.py`、`pipeline.py`

`build_analysis_report(...) -> AnalysisReport`，`export_report(report, out_dir) -> dict[str, Path]`。`analyze_video(video_path, out_dir, reference_video=None, ...) -> AnalysisReport` 负责调用完整流程。报告至少输出 HTML、Markdown、JSON、CSV 和 PNG 图表。

## 5. CLI 与 UI

`python -m mtt demo --out out_demo` 使用已知合成关键点和视频执行下游分析。`python -m mtt analyze <video> [--ref <ref_video> | --template auto|forehand|backhand] --out <dir>` 使用姿态后端进行推理。`app.py` 通过 `pipeline.py` 运行分析，复用报告中的指标和建议格式，通过 `video.py` 转码 WebM 预览。

## 6. 测试策略

测试不得依赖网络或真实视频。使用确定性合成关键点序列验证分拍、分类、指标和 DTW，使用 OpenCV 生成短视频验证读写和端到端 CLI。MediaPipe 后端单独在模型存在时测试，环境缺少可用模型时应清晰跳过或返回可诊断错误。
