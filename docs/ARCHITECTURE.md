# MTT V6 架构与接口

## V7 坐标与标定约定

`ClipConfig.crop_rect` 使用原片像素的半开矩形 `(x1, y1, x2, y2)`。`normalize_crop_rect`
负责边界检查、最小 64×64 检查和偶数宽高对齐。解码得到的每帧在进入姿态、追球和标注前
直接切片为连续数组，不生成中间 MP4。手动台面、球网四点和球员框也以原片坐标保存，应用
裁剪时减去 `(x1, y1)` 并裁到局部画布。

`CourtGeometry.table_polygon` 和 `net_polygon` 都是有序四点。台面顺序为左远、右远、右近、
左近，球网顺序为网顶左、网顶右、网底右、网底左。台面区域优先使用多边形判断弹台，球网
顶边、底边和网高由四点推导。自动、本地和 API 标定结果也会补齐四点球网多边形。

`CalibrationKeyframe` 保存帧号、时间、机位、来源、台网四点和多帧球员锚点。固定机位的
同类手动标定按对应顶点取中位数，移动机位按时间分段使用最近关键帧，跨切镜头按 `scene_id`
隔离。`analyze_video` 与 Web 分析接口同时接受 `calibration_keyframes`，并继续支持旧的
`preview_anchor` 单帧参数。

## V6 原生 Web 工作台、硬件编解码与 API 智能探测

- **原生 Starlette Web Studio（`mtt/web/server.py`、`mtt/web/jobs.py`）**：通过 `python -m mtt web` 启动本地单页工作台，前后端接口严格遵循 [`docs/WEB_API_CONTRACT.md`](WEB_API_CONTRACT.md)。提供本机视频零拷贝直开（`POST /api/videos/open-local`）、完整支持 HTTP `Range` (`206 Partial Content`) 的原片与标注视频流式服务、任意帧台网与候选球员预览（`POST /api/videos/{id}/preview`），以及异步任务管理器 `JobManager`（`scan`、`analyze`、`demo`，支持 `ProgressUpdate` `0% ~ 100%` 单调进度轮询与任务取消，并在完成时附带完整 `players_view`、`overview_lines` 与下载 `urls`）。
- **RTX 5070 Ti 实时遥测与 H.264 硬编直出（`mtt/gpu_monitor.py`、`mtt/video.py`）**：`query_gpu_status()` 惰性探测 CUDA、NVML（核心/编解码利用率、显存、功耗、温度）与本地 FFmpeg `h264_nvenc` 可用性，无独显环境始终返回稳定零值结构。视频读取优先启用 `cv2.CAP_FFMPEG`；标注视频导出通过 `_FFmpegWriter` 按 `ComputeConfig.encoder_preference`（`auto` 优先 `h264_nvenc` → `libx264` → OpenCV 回退）直出带 `-movflags +faststart` 的 `yuv420p` H.264 MP4，浏览器无需二次转码 WebM 即可即点即播。
- **`Sub2API` 无硬编码内存解析（`mtt/models.py`、`mtt/api_calibration.py`）**：`ApiProviderConfig.provider` 扩展为 `("openai", "sub2api", "deepseek", "custom")`，其中 `"sub2api"` 预设默认 `base_url=""`、`model="gpt-6.2-sol"`、`api_key_env="SUB2API_API_KEY"`，绝不在代码或配置中硬编码任何网关域名。`_resolve_runtime_provider(provider)` 仅在请求当刻于内存中按优先级解析：
  - Base URL：`provider.base_url` → `SUB2API_BASE_URL` 环境变量 → `~/.codex/config.toml` `[model_providers.custom].base_url`（标准库 `tomllib` 安全解析，URL 无路径时自动补齐 `/v1`）；
  - API Key：`api_key_scope` 会话临时密钥 → `provider.api_key_env` 环境变量 → `~/.codex/config.toml` `[model_providers.custom].experimental_bearer_token`；
  - Extra Headers：当命中本机 `~/.codex/config.toml` 且配置了 `http_headers` 时，仅在当次 HTTP 请求头中合并；所有从本机配置读取的 URL、Token 与 Header 值均不会进入返回结构、异常消息、日志或导出报告 `metadata`。
- **API 测活、模型拉取与视觉能力推断（`infer_model_vision`、`probe_api_provider`、`POST /api/system/api-probe`）**：`infer_model_vision(provider, model, explicit)` 统一判断模型多模态能力（`deepseek` 提供商及 `deepseek-chat`、`deepseek-reasoner`、`gpt-3.5*`、`o1-mini*`、`codex-auto-review*` 等前缀判定为纯文本 `False`）。`probe_api_provider(provider, verify_vision=False)` 请求 `/models`（遇 404/405 自动回退轻量 `ping` 对话）获取模型列表与每个模型的视觉能力标签；当 `verify_vision=True` 时发送 64×64 浅灰测试 JPEG 实测图像输入，若抛出 `VisionUnsupported` 则自动将 `supports_vision` 置为 `False`，并返回精确的 `unlocked_features`、`locked_features` 与 `vision_warning` 供 Web Studio 与 Streamlit 同步禁用看图标定控件、提示纯文本能力边界。

## V5 增强接口

- `ComputeConfig(api_provider=ApiProviderConfig(...), enable_api_calibration=False, enable_api_stroke_refiner=False)`。统一读 `config.api`，未给嵌套配置则使用 V4 三个扁平字段。独立开关控制标定与精判；原教练开关保持 API / hybrid 模式语义。网页在 `with api_key_scope(password):` 内执行分析或预览。只有 HTTP 层读取 `provider.get_key()`。不得记录原始请求、异常内容、密钥或图像。
- `api_calibration.chat_completion(provider, messages) -> str` 供三个入口共享。错误抛出只含安全摘要的 `ApiError`，不支持图像抛出其子类 `VisionUnsupported`。`calibrate_scene(video_path, frame_span, config, *, scene_id=1, anchor_frame=None) -> ApiCalibrationResult` 接收 ComputeConfig，显式调用即标定，由流水线判断开关。每个选中机位最多发送三帧。成功时 court.source 为 api_vision，anchor.image 为画好台桌、球网和编号的 BGR 图，anchor.handedness 为编号到持拍手，失败时 reason 供显示。用户指定台面优先，预览 API 结果可复用。
- `taxonomy.classify_strokes(sequence, strokes, metrics, *, court=None, ball=None, first_impact=None)` 在片内时间轴原地补全每拍，first_impact 是该回合所有球员最早触球帧。特征写入 Stroke.technique_features，comparison.technique_advice(code) 返回中文建议。细类使用 models.TECHNIQUES，保留粗类。API 精判使用原片帧号和对应球员 ROI，结果更新技术、依据、来源、建议，异常保留本地判定。

### 标定、身份与回退

1. 优先复用对应机位的 API 预览。手动设置台框或网线时沿用本地校正。自动标定在最靠近代表帧的保留片段内选 2～3 帧，一次请求返回 `frames` 数组。每帧携带原片 `frame_index`、归一化台框或四角、网柱顶点、视角、球员和置信度。坐标越界、框退化或多帧缺乏共识时回退本地。台网和相近球员框按中位数融合，快速移动时保留锚点位置。
2. `CourtGeometry.camera_view` 保留斜视信息，`orientation` 映射到已有站位主轴。姿态关联和追球共用当前机位的几何。主锚点用于双向追踪，其他机位用本地框筛选对打者并依靠外观延续身份。持拍手未知时使用腕部活动量。标定图、衣着直方图和原始响应不进入报告。
3. 已知文本模型跳过发图。若标定接口拒绝图片，流水线仅在当前任务中将后续机位和精判切换为非视觉模式。超时、无效响应或缺少密钥保留本地结果，安全提示进入 warnings。

### 逐拍细分

切段内先校核触球、计算指标，再按原片回合确定参与分拍的球员中谁先击球。规则综合腕速、挥拍仰角、引拍高度、台内外、球路和发球准备。正反手各 6 类，加削球、挡球、放高球共 15 类，另有 unknown 和 other。分类编码与中文名由 `TECHNIQUES` 统一维护，`technique_confidence` 为规则或模型评分。

回写原片帧号后，`api_stroke_classifier.refine_strokes` 按时间给所选球员的拍次编号。每批最多 5 拍视觉三联图或 32 拍文本特征。按 ID 校验技术、置信度、依据和建议，重复编号、无效细类和正反手冲突只影响对应拍次。API 不修改粗类、触球时刻或 DTW 对比。教练在精判之后读取结构化摘要。视频使用英文缩写，报告按球员汇总细类分布，CSV 逐拍附带所在机位的标定来源。

## V4 时间轴与模块契约

- 公共类型见 `mtt/models.py`。所有选段均用原片帧半开区间 `FrameSpan(start_frame, end_frame)`，片内算法从 0 计帧。旧 Stroke 和 phases 仍是闭区间。按原片时间顺序构建 `TimelineMap(spans, fps)`，original_to_local 返回 (片段下标, 片内帧)，original_to_compact 返回导出帧，跳过时均返回 None。反向使用 local_to_original(index, frame) 和 compact_to_original(frame)。full 导出整部原片，未选帧不做姿态标注，时间不压缩。
- video.probe_video(path) 返回 VideoInfo，read_frame_at(path, frame_index=None, time_sec=None) 返回 BGR 图。read_video_range、sample_video 和 read_video_spans 均迭代 (原片帧号, 原片秒, BGR)。court.detect_court 新增 anchor_frame 和 frame_span 两个可选关键字。
- rally.scan_video_segments(video_path, clip_config=..., sample_fps=6.0) 返回 VideoScanResult。scenes、rallies 按时间顺序覆盖整个选区，含跳过段，编号均从 1 开始且全片唯一。ClipConfig.frame_span(video) 将秒转换为选区。selected_rallies 是用户明确指定的编号，None 沿用自动选择。force_keep_spans 是原片帧区间。primary_only 只保留 is_primary。rally.parse_timecode(text) 返回秒，format_timecode(seconds) 返回字符串。
- tracker.preview_players(video_path, frame_index=None, *, time_sec=None, scene_id=1, frame_span=None, ...) 返回可解包的 PreviewAnchor。pipeline.analyze_video 新增 clip_config=None, scan_result=None, preview_anchor=None。姿态、球路、精修只接收片内连续帧。一次任务使用 `with pose.InferenceSession() as session`，调用 scheduled_analysis(..., frame_span=span, session=session, tracking_context=context)，context 是传给 stable_sequences 的额外关键字字典。refine_sequences(..., frame_span=span) 和 ball.track_ball(..., frame_span=span)。pipeline 使用 session.ball_detector(settings, info, factory) 代替分段创建和关闭，session 统一关闭。每段重置时序状态。
- write_annotated_video 新增 timeline=None, export_mode="compact", scenes=(), rallies=()。提供 timeline 时，各人的 PoseSequence.frames 按保留帧紧凑排列（长度 timeline.frame_count，缺人补空姿态），每个 PoseFrame 的 frame_index 和 timestamp、Stroke、球路事件均已回写原片坐标。按 SceneSegment.court 绘制，禁止跨段连线。
- 报告 frame_count 为分析帧数，clip_summary 包含 start_sec, end_sec, kept_ratio, skipped_idle_sec, skip_mode, export_mode, scene_mode, preset。每个 RallySegment 写入 export_start_sec、export_end_sec，紧凑版跳过段为 None。SceneSegment.stats 保存分机位统计，identity_ambiguous 提示确认，Stroke.scene_id/rally_id 标记来源。warnings 为字符串列表，stage_timings 按秒记录。外观和锚点图像不进入报告。

## 选段和跨机位处理

扫描按默认每秒 6 帧取缩略图，利用分区角点双向光流估计全局运动。比较对齐后的灰度和色度变化、HSV 直方图、台面几何，在可疑切点附近逐帧复核。邻帧的重复节律用于标记疑似慢放。强烈持续运镜、特写、回放单列，人工保留这些镜头时排除实速统计。推荐帧优先来自首个入选回合的活动区，综合台面、两侧人形轮廓、网线和清晰度打分。

空闲、疑似开始、打球中、疑似结束四种状态在单个镜头内转换。按原片 FPS 对前后留白取整，合并相邻短停顿。手动恢复区间先裁到当前回合，再合并重叠部分。报告的 kept_spans 保留精确片段，支持一个回合内多次局部恢复。skipped_idle_sec 仅统计跳过的空闲帧，保留率以整个选区为分母。

有匹配的扫描缓存时优先使用。未指定回合且使用全部机位时，短于最短回合的片段可直接分析。off 模式启用切镜检测时先抽查五处，明显变化才触发完整扫描，单镜头省去活动粗扫。短暂插入后很快切回的机位可能落在抽查点之间，建议先用 scan 或网页检查时间轴。关闭切镜检测后按单机位处理。

## 兼容接口

1. `court.detect_court(video_path, table=None, court_roi=None) -> CourtGeometry`。原图像素，矩形为左上、右下 x1,y1,x2,y2，网柱为两个顶点。side 左右对打，end 远近对打。source 取 auto/manual/fallback。低置信度布局放宽约束。
2. `pose.scheduled_analysis(..., court=court)` 透传给 `PlayerTracker(fps, enable_reid, face_hook, court=court)`，有球场时默认衣着锁定。调用 `stable_sequences(history, fps, width, height, court=court, max_players=config.max_players, preview_ids=config.preview_ids, info=info)`。info["locked_players"] 为已固化模板的最终编号列表。候选按躯干中心横坐标排序，从 1 起。旧 target_players 只控制报告。旧调用仍能将 PreviewAnchor 解包为 (BGR 图, 编号列表, CourtGeometry)。
3. 锁定后按需调用 `pose.refine_sequences(video_path, sequences) -> dict`，再对每人调用 `smoothing.smooth_sequence(sequence) -> PoseSequence`。姿态坐标保持归一化。旧 scheduled_analysis 的联合检测入口保留兼容。
4. `ball.track_ball(path, sequence, table=None, detector=None, *, court=None, players=None, config=None, info=None)`，players 是编号到 PoseSequence 的映射。传入 detector 实例，由调用者创建、关闭和处理回退。按配置批推理，诊断 detected_frames 只统计主轨实测帧。随后分拍、校正触球、指标与报告。

## 数据流与资源释放

`analyze_video` 按选中的片段执行 `_analyze_clip`。在机位内围绕代表帧采样中值背景，再用 HSV 分割、凸包四边形与霍夫白线选择台面和网顶。左右与远近对打分别按不同主轴划分站位区。切换机位后独立标定，手动台面框只应用于训练视频。

InferenceSession 在任务内复用 GPU 姿态和球检测权重，任务结束或异常时统一关闭。MediaPipe VIDEO 自带时序跟踪，按段新建。每段重建球员关联、平滑、球轨搜索和插值状态，清空 TrackNet 三帧窗口、CPU 运动历史。跨段复用的自定义时序后端应提供 reset()。裁切精修再次解码该段，按各轴 25% 边距裁切送入 MediaPipe IMAGE 模式。肩髋位置一致才接受精修，缺点保留原观测。One Euro 按时间戳处理每人的每个坐标，缺测重置。根据肩髋高度缩放防抖速度系数和分拍门限。球路使用独立解码，按球员姿态估计腕部相对肩部的动作窗口。回退时仅重跑失败的阶段。最后分拍、球路校核、指标、对比、可选点评和标注导出。

两个 FIFO 队列各容纳一批，解码器保留不足整批的末尾帧。主线程按批次推理，单个消费者核对帧号后依次更新关联和卡尔曼状态。正常结束发送哨兵，异常时取消事件与限时队列操作解除阻塞，等待工作线程退出并关闭生成器、视频句柄和模型。仅后端失败触发降级，重试从第 0 帧重建状态。`use_pipeline=False` 在当前线程顺序执行同样的函数，仍保留批量推理。切换批大小或精度可能导致模型浮点差异。

```python
from mtt import ClipConfig, ComputeConfig, analyze_video, scan_video_segments

config = ComputeConfig(mode="hybrid", batch_size=16, use_fp16=True, use_pipeline=True,
                       enable_api_coach=False, ball_backend="auto")
clip = ClipConfig(skip_mode="smart")
scan = scan_video_segments("train.mp4", clip_config=clip)
report = analyze_video("train.mp4", "out/session", compute_config=config,
                       clip_config=clip, scan_result=scan, enable_reid=True, track_ball=True)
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
