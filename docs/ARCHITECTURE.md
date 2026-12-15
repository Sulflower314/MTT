# MTT V2 架构与接口

## 数据流

```text
CLI / Streamlit → pipeline.analyze_video
  ├─ pose.scheduled_poses → tracker.PlayerTracker → 每人一个 PoseSequence
  ├─ ball.track_ball → BallTrack
  ├─ 选中球员 → segment_strokes → refine_impacts → compute_stroke_metrics
  ├─ 同类参考拍或模板 → DTW → 规则建议 → 可选 coach_api
  └─ AnalysisReport → 标注 MP4、HTML、Markdown、JSON、分人 CSV 与 PNG
```

视频按帧读取。姿态提取、可选球检测、最终标注分别顺序解码，内存中保留姿态、球心和特征。演示复用相同的关联、球检测、校核、比较和导出路径，姿态输入由合成器提供。训练与参考视频各自创建后端实例。

```python
from mtt import ComputeConfig, analyze_video
from mtt.ball import TableConfig

config = ComputeConfig(mode="hybrid", pose_device="auto", ball_device="cpu",
                       enable_api_coach=False, gpu_weights="models/pose.pt")
report = analyze_video("train.mp4", "out/session", compute_config=config,
                       target_players="1,2", enable_reid=True, track_ball=True,
                       table=TableConfig(net_x=640, net_top_y=390, table_y=440, length_px=900))
for player in report.players:
    print(player.player_id, len(player.strokes), player.coach)
```

## 调度与后端

- `models.ComputeConfig` 是不可变配置。CPU 和 API 默认使用本地 MediaPipe。GPU 和混合模式探测 torch、ultralytics、CUDA、onnxruntime 及其 CUDA provider。默认 GPU 适配器 `yolo_pose_gpu` 读取本地 COCO 17 点姿态权重。ONNX 探测供自定义后端使用。GPU 模式显式报错，混合模式失败后从头用 CPU 解码。报告 `metadata` 记录实际 `backend`、`pose_device`、`ball_device`、可选探测结果和回退说明。参考视频设备单列在 `reference_compute`。
- 用 `register_pose_backend(name, factory)` 注册。CPU 自定义后端通过 `backend=name` 指定，GPU 自定义后端通过 `ComputeConfig(gpu_backend=name, mode="gpu")` 指定。实例实现 `estimate(frame_bgr, timestamp_ms)`，接受 BGR 图和严格递增的整数毫秒，返回一个 `PoseFrame`、多人列表或 `None`。每个视频结束或异常退出时执行 `close()`。GPU 工厂在配置了权重时收到 `weights`。
- `extract_players` 默认向 MediaPipe 传入 `num_poses=4`，返回编号到序列的映射。旧接口 `extract_pose_sequence` 返回首个序列。帧号从 0 开始，内部时间单位为秒。缺测帧用空关键点列表保持时间轴。无人时用内部编号 0 保存时间轴，报告的 `players` 为空。
- `mtt.ball.BallDetector` 是结构化协议。检测器实现 `detect(image)`，按优先级返回像素球心 `[(x, y), ...]`。接入 TrackNet 或 YOLO 时向分析函数传入无参 `ball_detector_factory`，由适配器维护帧窗口。GPU 检测器声明 `device = "gpu"`。内置 `MotionDetector` 使用 CPU，显式指定 GPU 球检测但缺少插件时按模式报错或降级。

## 关联与缺测

`PoseFrame` 沿用 MediaPipe 的 33 点顺序。肩 11/12、肘 13/14、腕 15/16、小指 17/18、食指 19/20、髋 23/24、膝 25/26、踝 27/28、脚尖 31/32。缺少的点必须将可见度设为 0。坐标非有限或可见度低于 0.5 时视为缺测。YOLO 适配器只填充有对应关系的点。

`tracker.PlayerTracker` 根据肩髋中心和人体框过滤边缘与过小目标。用平滑速度预测中心和框，距离、尺度门限排除不合理跳变，按距离和 IoU 建立代价矩阵，使用线性分配求一对一匹配。开启 `enable_reid` 时提取躯干中心区域的 HSV 直方图，歧义和重入才计入外观差异。可选 `face_hook(image, pose)` 返回同维归一化向量或 None，默认无模型，特征不落盘。两人重叠且唯一候选代价相近时留空。约半秒后过期。按轨迹最初约 0.3 秒的横坐标中位数排序，短暂出现的目标不编号。

## 球路与触拍

1. `MotionDetector` 用相邻帧灰度差检查运动，分别筛选白色和橙色小圆斑。首帧缺少前帧。四维卡尔曼状态为像素位置与每帧速度，在预测中加入竖直重力项。折返时重置速度，短缺口最多外推 3 帧。孤立观测过滤，预测帧标记 `predicted`。
2. `TableConfig` 的坐标单位是原图像素。未指定时，先在首帧用 Canny 和概率霍夫变换查找横跨中心的台边，再以画面比例兜底。假设侧视、方形像素、标准台长 2.74 m 和网高 0.1525 m。相邻实测球心距离乘 FPS 得到 px/s，乘 `2.74 / length_px` 得近似 m/s。球心跨越网柱时线性插值，网顶 y 减球心 y 后按画面高度归一化，并按同一比例换算厘米。
3. 台面附近速度由下变上且水平方向未反转时记弹台。横向反转且相邻速度点积为负时记折返。事件以帧号关联 `BallTrack.points`。轨迹中断、预测帧和事件分割飞行段。每段至少 6 帧，剔除高残差拟合，取二次项加速度中位数。竖直加速度相对 9.81 m/s² 的偏差结合弹台速度比、反射角差和触拍腕部方向估计 `topspin`、`backspin` 或 `no_spin`。显著横向加速度给出 `sidespin` 提示，证据不足返回 `unknown`。这是一组未标定的二维启发式规则。
4. `segment_strokes` 根据主手腕速度峰分拍，`Stroke.active_side` 独立于正反手分类。可用 `SegmentationConfig(classifier=...)` 注入 `StrokeClassifier`。`refine_impacts` 在拍内腕峰附近检查折返点，按球与持拍腕的像素距离一对一分配。保留 `raw_impact_frame`，校正 `impact_frame`、`impact_source` 和三个闭区间阶段。无球、远离手腕或仅有预测时继续用腕峰。

## 指标、对比与输出

`StrokeMetrics.feature_series` 是逐帧序列。像素坐标用于角度，归一化画面坐标用于平移与速度。有效样本少于 70% 时排除该序列，其他缺口线性插值。新增击球帧指标要求该帧有有效观测。手部优先食指，缺失时使用小指。侧视、斜视会改变投影角度。

`comparison.dtw_compare` 使用共有特征，双髋横纵坐标先减去起始值。按提示阈值缩放后共用一条对齐路径，以原单位汇总平均绝对差。引拍时长另算。按学员侧引拍、击球和随挥分组，逐拍生成规则建议。内置模板为示例，旧模板仅匹配已有字段。

`coach_api.coach_player` 仅对启用云端的 API 或混合模式发起请求，每位有有效挥拍的球员一次。向 `api_base_url/chat/completions` 发送结构化 JSON 摘要，凭据从 `api_key_env` 读取，禁用重定向，远程要求 HTTPS。缺少配置、超时、HTTP 错误或响应结构无效时保留本地建议。原始响应、请求头和环境变量值不写入报告。

`AnalysisReport.players` 的每个 `PlayerReport` 持有独立的 `strokes`、`metrics`、`comparisons`、汇总 `comparison`、`coach`、元数据和图表及 CSV 路径。无匹配的逐拍对比为 null。顶层旧字段兼容首位选中球员，`ball` 全片共享，禁用时为 null。JSON 不允许非有限值。CLI、HTML、Markdown 与 Streamlit 复用 `reporting.py` 的摘要与表格格式。

## 回归测试

`.venv\Scripts\python -m pytest -q` 使用项目内临时目录。原测试覆盖单人兼容、视频读写、模型空帧和 UI 上传。V2 测试覆盖交叉遮挡、外观、重入、选人、关节缺测、标定、球路、旋转、触拍、设备降级、模拟 API、双人报告与 Streamlit 切换。GPU 模拟和合成轨迹不提供真实硬件性能或实拍精度结论。
