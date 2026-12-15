# MTT V3 架构与接口

## V3 模块约定

1. `court.detect_court(video_path, table=None, court_roi=None) -> CourtGeometry`。原图像素，矩形为左上、右下 x1,y1,x2,y2，网柱为两个顶点。side 左右对打，end 远近对打。source 取 auto/manual/fallback。低置信度布局放宽约束。
2. `pose.scheduled_analysis(..., court=court)` 透传给 `PlayerTracker(fps, enable_reid, face_hook, court=court)`，有球场时默认衣着锁定。调用 `stable_sequences(history, fps, width, height, court=court, max_players=config.max_players, preview_ids=config.preview_ids, info=info)`。info["locked_players"] 为已固化模板的最终编号列表。首帧候选按中心横坐标排序，从 1 起，preview_ids 非空时按该编号选轨并保留编号。旧 target_players 只控制报告。预览接口 `tracker.preview_players(video_path, frame_index=0, *, config=None, table=None, backend="mediapipe") -> (BGR图, 编号列表, CourtGeometry)`。
3. 锁定后按需调用 `pose.refine_sequences(video_path, sequences) -> dict`，再对每人调用 `smoothing.smooth_sequence(sequence) -> PoseSequence`。姿态坐标保持归一化。旧 scheduled_analysis 的联合检测入口保留兼容。
4. `ball.track_ball(path, sequence, table=None, detector=None, *, court=None, players=None, config=None, info=None)`，players 是编号到 PoseSequence 的映射。传入 detector 实例，由调用者创建、关闭和处理回退。按配置批推理，诊断 detected_frames 只统计主轨实测帧。随后分拍、校正触球、指标与报告。

## 数据流与资源释放

`analyze_video` 为每段视频分别执行 `_analyze_clip`。先采样中值背景，再用 HSV 分割、凸包四边形与霍夫白线选择台面和网顶。左右与远近对打分别按不同主轴划分站位区。只保留一套全片几何，明显转场或移动镜头应分段处理。手动台面框只应用于训练视频，旧 TableConfig 标量沿用于参考视频。

姿态批处理后释放模型，必要时再次解码，按各轴 25% 边距裁切送入 MediaPipe IMAGE 模式。肩髋位置一致才接受精修，缺点保留原观测。One Euro 按时间戳处理每人的每个坐标，缺测重置。根据肩髋高度缩放防抖速度系数和分拍门限。球路使用独立解码，按球员姿态估计腕部相对肩部的动作窗口。回退时仅重跑失败的阶段。最后分拍、球路校核、指标、对比、可选点评和标注导出。

两个 FIFO 队列各容纳一批，解码器保留不足整批的末尾帧。主线程按批次推理，单个消费者核对帧号后依次更新关联和卡尔曼状态。正常结束发送哨兵，异常时取消事件与限时队列操作解除阻塞，等待工作线程退出并关闭生成器、视频句柄和模型。仅后端失败触发降级，重试从第 0 帧重建状态。`use_pipeline=False` 在当前线程顺序执行同样的函数，仍保留批量推理。切换批大小或精度可能导致模型浮点差异。

```python
from mtt import ComputeConfig, analyze_video
from mtt.ball import TableConfig

config = ComputeConfig(mode="hybrid", batch_size=16, use_fp16=True, use_pipeline=True,
                       enable_api_coach=False, ball_backend="auto")
report = analyze_video("train.mp4", "out/session", compute_config=config,
                       target_players="1,2", enable_reid=True, track_ball=True,
                       table=TableConfig(net_x=640, net_top_y=390, table_y=440, length_px=900))
for player in report.players:
    print(player.player_id, len(player.strokes), player.coach)
```

## 调度与后端

- `models.ComputeConfig` 是不可变配置。CPU 和 API 默认使用本地 MediaPipe。GPU 和混合模式探测 torch、ultralytics、CUDA、onnxruntime 及其 CUDA provider。默认 GPU 适配器 `yolo_pose_gpu` 读取本地 COCO 17 点姿态权重。默认首选 `models/yolo11l-pose.pt`，再尝试 `models/yolo11m-pose.pt`。配置默认尺寸 960，置信度 0.35。GPU 模式显式报错，混合模式失败后从头用 CPU 解码。报告 `metadata` 记录实际 `backend`、`pose_device`、`ball_device`、可选探测结果和回退说明。参考视频设备单列在 `reference_compute`。
- 用 `register_pose_backend(name, factory)` 注册。CPU 自定义后端通过 `backend=name` 指定，GPU 自定义后端通过 `ComputeConfig(gpu_backend=name, mode="gpu")` 指定。实例实现 `estimate(frame_bgr, timestamp_ms)`，接受 BGR 图和严格递增的整数毫秒，返回一个 `PoseFrame`、多人列表或 `None`。每个视频结束或异常退出时执行 `close()`。GPU 工厂在配置了权重时收到 `weights`。
- `extract_players` 默认向 MediaPipe 传入 `num_poses=4`，返回编号到序列的映射。旧接口 `extract_pose_sequence` 返回首个序列。帧号从 0 开始，内部时间单位为秒。缺测帧用空关键点列表保持时间轴。无人时用内部编号 0 保存时间轴，报告的 `players` 为空。
- `BatchPoseBackend.estimate_batch(frames_bgr, timestamps_ms)` 可选，按输入顺序为每帧返回单人、多人或空结果。旧后端逐帧调用。YOLO 使用设备 0 和图像列表，每批一次预测。旧版半精度参数为 `half=True`，新版使用 `quantize=16`。按每幅原图尺寸归一化，最终时间取视频原始秒数。
- `register_ball_detector(name, factory)` 注册无参工厂，或直接传 `ball_detector_factory` 覆盖。实例实现 `detect(image)`，返回按置信度排序的像素球心列表，可选 `detect_batch(images)` 返回逐帧列表。V3 独立追球阶段在主线程检测，旧联合调度入口保留 GPU 主线程与 CPU 消费线程的分工，均可提供 `close()`。
- `auto` 将 ONNX、TorchScript 或文件名含 tracknet 的权重交给 TrackNet，其他 .pt 交给 YOLO。未配置时优先查找本地 `models/tt_ball_yolo.pt`，默认尺寸 1280，置信度 0.15。缺少模型、缺少 CUDA 或自动选择失败时回退到 `motion_cpu`。YOLO 单类权重直接取框中心，多类模型按 sports ball 等类别、大小、长宽比和局部亮度过滤。
- TrackNet 接收从旧到新的三帧 RGB，归一化至 [0, 1]，形状 N×9×H×W。默认 640×360，ONNX 静态尺寸优先，固定批次末尾重复填充后裁去。TorchScript .pt 必须含可执行网络，单独的 state_dict 需要先由原架构导出。前两帧返回空列表，跨批保留最近两帧。输出 N×H×W、N×1×H×W 或 N×3×H×W 概率图，最后一个通道对应当前帧。峰值低于 0.5 视为缺测，在主峰附近对半峰值以上像素求加权质心并还原到原图。
- `metadata` 记录实际最大批次 `batch_size`、任一 GPU 后端的半精度状态 `fp16_active`、`pipeline_active`、`gpu_name`、`ball_backend`。未使用显卡时名称为 null。`pose_seconds` 累计姿态调用用时，`pose_fps` 仅统计这些调用。`analysis_seconds` 包含设备探测、模型初始化、重试、解码和追踪。`total_seconds` 截止到主片标注完成，`total_fps` 为主片帧数除以该耗时。

## 关联与缺测

`PoseFrame` 沿用 MediaPipe 的 33 点顺序。肩 11/12、肘 13/14、腕 15/16、小指 17/18、食指 19/20、髋 23/24、膝 25/26、踝 27/28、脚尖 31/32。缺少的点必须将可见度设为 0。坐标非有限或可见度低于 0.5 时视为缺测。YOLO 适配器只填充有对应关系的点。

每人每轴用位置和速度组成 2×1 float32 状态，联合运动外推、IoU、上衣及下装 HSV 直方图进行线性分配。无遮挡且关节可信才学习模板，固化时保存锚点，后续衣着仅在接近锚点时以 0.008 权重更新。锁定后允许 1.8 秒重接，长遮挡必须双区都匹配。按持续时间、人体尺度、相对肩部的腕速和台网站位评分，可靠布局下优先每端一人。外观特征不写入报告。

## 球路与触拍

1. 用角点光流估计画面平移，再对相邻不同画面做前后差分交集。CPU 查找白色和橙色圆斑，GPU 合并模型候选和运动拖影。过滤包络外、静态热点、躯干和腿部反光，保护腕部及挥拍方向。双方明确时限制过网走廊及动作时间。预测附近没有合格候选时，YOLO 裁取 384 像素窗口放大重检。多条候选轨按运动连续性、过网、折返和重力评分，短缺口最多插值 4 帧，长间隔另起回合。诊断仅将最终主轨非插值点计为实测。候选剔除按点计，检出率不代表定位精度。
2. `TableConfig` 使用原图像素。手工标量覆盖对应自动估值。物理换算假设侧视、方形像素、标准台长 2.74 m 和网高 0.1525 m。相邻实测球心距离乘 FPS 得到 px/s，乘 `2.74 / length_px` 得近似 m/s。球心跨越网柱时线性插值，网顶 y 减球心 y 后按画面高度归一化，并按同一比例换算厘米。
3. 台面附近速度由下变上且水平方向未反转时记弹台。横向反转且相邻速度点积为负时记折返。事件以帧号关联 `BallTrack.points`。轨迹中断、预测帧和事件分割飞行段。每段至少 6 帧，剔除高残差拟合，取二次项加速度中位数。竖直加速度相对 9.81 m/s² 的偏差结合弹台速度比、反射角差和触拍腕部方向估计 `topspin`、`backspin` 或 `no_spin`。显著横向加速度给出 `sidespin` 提示，证据不足返回 `unknown`。这是一组未标定的二维启发式规则。
4. `segment_strokes` 根据主手腕速度峰分拍，`Stroke.active_side` 独立于正反手分类。可用 `SegmentationConfig(classifier=...)` 注入 `StrokeClassifier`。`refine_impacts` 在拍内腕峰附近检查折返点，按球与持拍腕的像素距离一对一分配。保留 `raw_impact_frame`，校正 `impact_frame`、`impact_source` 和三个闭区间阶段。无球、远离手腕或仅有预测时继续用腕峰。

## 指标、对比与输出

`StrokeMetrics.feature_series` 是逐帧序列。像素坐标用于角度，归一化画面坐标用于平移与速度。有效样本少于 70% 时排除该序列，其他缺口线性插值。新增击球帧指标要求该帧有有效观测。手部优先食指，缺失时使用小指。侧视、斜视会改变投影角度。

`comparison.dtw_compare` 使用共有特征，双髋横纵坐标先减去起始值。按提示阈值缩放后共用一条对齐路径，以原单位汇总平均绝对差。引拍时长另算。按学员侧引拍、击球和随挥分组，逐拍生成规则建议。内置模板为示例，旧模板仅匹配已有字段。

`coach_api.coach_player` 仅对启用云端的 API 或混合模式发起请求，每位有有效挥拍的球员一次。向 `api_base_url/chat/completions` 发送结构化 JSON 摘要，凭据从 `api_key_env` 读取，禁用重定向，远程要求 HTTPS。缺少配置、超时、HTTP 错误或响应结构无效时保留本地建议。原始响应、请求头和环境变量值不写入报告。

`AnalysisReport.players` 的每个 `PlayerReport` 持有独立的 `strokes`、`metrics`、`comparisons`、汇总 `comparison`、`coach`、元数据和图表及 CSV 路径。无匹配的逐拍对比为 null。顶层旧字段兼容首位选中球员，`ball` 全片共享，禁用时为 null。JSON 不允许非有限值。CLI、HTML、Markdown 与 Streamlit 复用 `reporting.py` 的摘要与表格格式。

## 回归测试

`.venv\Scripts\python -m pytest -q` 使用项目内临时目录。原测试覆盖单人兼容、视频读写、模型空帧和 UI 上传。V2 测试覆盖交叉遮挡、外观、重入、选人、关节缺测、标定、球路、旋转、触拍、设备降级、模拟 API、双人报告与 Streamlit 切换。V2.1 另测批处理、降级、线程异常、串并行一致性和 UI 参数。CUDA 测试使用现有姿态权重、本地初始化的 YOLO 检测头和微型 TorchScript 网络，缺少相应条件时跳过。ONNX 会话模拟只核对接口。合成轨迹不能评估实拍精度。
