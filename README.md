# MTT V6 乒乓球动作分析与原生 Web 工作台

MTT 先采样识别球台和球网，结合站位、衣着与挥拍活跃度筛选球员，再用台网和人体动作约束球路。程序按持拍手分拍，结合球路校核击球时刻，输出 15 类技术细类、逐拍指标、DTW 动作对比和中文建议。V6 新增**原生 Starlette Web Studio 单页工作台**、**`0% ~ 100%` 实时阶段百分比进度条**、**RTX 5070 Ti `CAP_FFMPEG` + `h264_nvenc` 硬编直出 H.264**、**`Sub2API` 无硬编码预设**以及 **API 一键测活、自动拉取模型列表与纯文本能力锁定提醒**。默认兼容本地 CPU、CUDA GPU 与混合模式。建议固定侧面机位，让球台两端、网顶、全身和持拍手都清晰入镜。

## 快速体验：V6 原生 Web 工作台与双人演示

在项目根目录用 PowerShell 运行，现有环境为 Windows、Python 3.13、`.venv` 和 `requirements.lock.txt` 中的依赖。

```powershell
# 启动 V6 原生 Web Studio 工作台（推荐，默认 http://127.0.0.1:8765）
.venv\Scripts\python -m mtt web --open-browser

# 运行命令行离线双人演示（加 --progress 在终端实时显示 0%~100% 进度）
.venv\Scripts\python -m mtt demo --out out_demo_v6 --progress

# 启动经典 Streamlit 界面（默认 http://127.0.0.1:8501）
.venv\Scripts\python -m streamlit run app.py
```

- **原生 Web Studio（`python -m mtt web`）**：支持拖拽上传与本机路径零拷贝直开、HTTP `Range` (`206 Partial Content`) 原片流式秒开、双游标节选时间轴、画布 SVG 球台/球网/锁人交互标定、顶部灵动岛 RTX 5070 Ti 实时遥测与 `0% ~ 100%` 实时进度条、单拍慢放循环复盘及原生 SVG 技战术诊断看板。
- **离线双人演示**：打开 `out_demo_v6/report.html` 或在 Web Studio 点击「双人合成演示」即可体验。演示生成 30 FPS、90 帧的双人对练 MP4，使用已知合成姿态，逐帧打乱输入次序后关联身份。球心由解码后的视频检测。1 号球员有正手、反手、正手三拍，2 号球员有反手、正手两拍。预期过网 6 次、弹台 6 次，触拍帧为 15、30、45、60、75。简笔人用于验证流程，真人检测准确率需用实拍视频另行评估。
- **经典 Streamlit 界面**：默认监听本机 `http://127.0.0.1:8501`，同样已接入 `0% ~ 100%` 进度回调、H.264 标注视频直播、`Sub2API (GPT)` 预设、一键测试连接拉取模型列表及纯文本无多模态锁定提醒。网页把原片、预览和结果保存到 `out/streamlit/<随机目录>/`。按 Ctrl+C 停止服务。

## 选段、预览与复盘

1. 上传训练视频，用滑块或时间码选择原片范围。起点包含在内，终点不包含。例如 30 FPS 下从 00:10 到 00:12 分析第 300 至 359 帧。
2. 快速扫描后检查回合表，手动恢复漏掉的短发球，取消误选的捡球或回放。网页默认智能保留。跳过比例很高时先复核时间轴，也可选完整分析。
3. 从推荐画面开始，切换机位或输入时间，按秒、按帧微调。核对台面多边形、网线和候选编号。灰色台面框表示置信度低。若定位到邻台，可按原片像素填写左、上、右、下坐标，例如 `120,287,520,306`。也可校正网柱横坐标、网顶和台面高度。勾选要跟踪的球员，留空则自动筛选，默认至多两人。
4. 开始分析后，按球员、机位、回合和拍次复盘。换机位后重新估计台网，按上下装颜色尝试沿用球员编号。有身份确认提示时，先核对该段画面再比较指标。外观特征仅在本地内存使用。

## 先扫描再分析

```powershell
.venv\Scripts\python -m mtt scan "训练.mp4" --start 00:10 --end 02:30 --preset doubles_training
.venv\Scripts\python -m mtt analyze "训练.mp4" --start 00:10 --end 02:30 --auto-skip --export-mode compact --out out/compact
.venv\Scripts\python -m mtt analyze "训练.mp4" --start 00:10 --end 02:30 --skip-mode smart --rallies 2,4 --preview-time 00:21 --preview-ids 1 --out out/chosen
.venv\Scripts\python -m mtt analyze "训练.mp4" --skip-mode fast --scene-mode primary_only --export-mode full --out out/full
```

时间以原片为准。回合编号包括时间轴上的未选段，请按同一区间和预设的扫描结果替换示例编号。预览时刻也应落在相应的选段内。

| 参数 | 含义 |
| --- | --- |
| `--skip-mode` | 旧 `analyze` 默认 `off` 完整分析。网页和 `scan` 默认 `smart`，保留疑似打球。用 `fast` 更严格筛选，有漏掉短回合的风险。`--auto-skip` 可开启智能跳过，`--no-auto-skip` 关闭 |
| `--preset` | 默认 `doubles_training` 兼顾双人训练中的单拍和连续对打。`match` 偏重连续回合。`solo_multiball` 允许单人练习和连续同侧动作 |
| `--scene-mode` | 默认 `all_valid` 分析可信球台机位。`primary_only` 只选主机位。固定镜头可用 `--no-detect-scenes` 关闭切镜检测 |
| `--export-mode` | 默认 `compact` 按时间拼接保留片段。`full` 输出整部原片，在选段上标注。两种模式都显示原片时间码 |

报告中的原片帧号从 0 开始。紧凑版中，若第一段保留 10 到 12 秒，第二段保留 30 到 35 秒，则导出视频第 2 秒对应原片第 30 秒。原片时间按帧号和视频标称 FPS 换算，变帧率素材可能存在偏移。切镜头、慢放和活动识别依赖画面特征，可能误判，尤其是同色衣着、强烈运镜和遮挡。请在扫描后复核。

## 分析本地训练视频

```powershell
.venv\Scripts\python -m mtt analyze "训练.mp4" --players all --reid --out out/pair
.venv\Scripts\python -m mtt analyze "训练.mp4" --players 2 --no-track-ball --template forehand --out out/p2
.venv\Scripts\python -m mtt analyze "训练.mp4" --players "1,2" --ref "教练.mp4" --out out/ref
.venv\Scripts\python -m mtt analyze "训练.mp4" --compute-mode hybrid --no-api-coach --out out/local
.venv\Scripts\python -m mtt analyze "训练.mp4" --track-ball --net-x 640 --net-top-y 390 --table-y 440 --table-length-px 900 --out out/measured
```

- `--preview-ids 1,3` 按预览画面的编号选轨，`--max-players 2` 设置自动筛选上限。每次使用单独的输出目录，同名结果会被覆盖。球员按最初稳定位置从左到右编号。默认 `--players all`，也可用正整数或逗号列表。只对选中球员分拍、计算指标和生成建议。未找到指定编号时提示可用编号。
- V3 默认使用上衣与下装双区颜色锁定。锁定后在 1.8 秒内尝试按颜色与位置重接。`--reid` 保留旧外观辅助接口。长时间出画、同色衣着、完全遮挡、远处观众和机位移动仍可能引起漏检或换号。
- 默认 `--template auto` 按类别匹配正反手模板。也可指定 `forehand`、`backhand`。使用 `--ref` 时优先取参考视频同编号球员，否则取首位球员，逐拍匹配首个同类动作。两种对比方式互斥。无匹配时保留指标。
- 默认 `--track-ball`。侧视标定参数使用原视频像素，原点为左上角，x 向右、y 向下。依次指定网柱横坐标、网顶纵坐标、台面纵坐标及球台全长像素数。未提供的值用多帧中值背景、台面轮廓与白线估计，失败时使用低置信度默认布局。手动标定优先。用参考视频时请确保标定也适用。

## RTX 5070 Ti Laptop GPU 高吞吐分析与 `h264_nvenc` 硬编直出

本机使用 CUDA 版 PyTorch、torchvision 和 Ultralytics，配合 `cv2.CAP_FFMPEG` 解码与 FFmpeg `h264_nvenc` 硬件编码器直出带 `+faststart` 的 H.264 `annotated.mp4`（无 NVENC 时自动回退 `libx264` 或 OpenCV 编码器，浏览器无需二次转码 WebM 即可原生流式拖拽播放）。加上 `--progress` 可在终端 `stderr` 实时查看 `0% ~ 100%` 阶段百分比、帧速与 ETA。

```powershell
.venv\Scripts\python -m mtt analyze out_demo_v6\demo.mp4 --compute-mode hybrid --batch-size 16 --fp16 --pipeline --progress --no-api-coach --out out/gpu16
.venv\Scripts\python -m mtt analyze out_demo_v6\demo.mp4 --compute-mode gpu --batch-size 1 --fp16 --no-pipeline --out out/serial
.venv\Scripts\python -m mtt analyze out_demo_v6\demo.mp4 --compute-mode cpu --out out/cpu
```

- GPU 和混合模式优先使用 `models/yolo11l-pose.pt`，缺失或无法加载时尝试 `models/yolo11m-pose.pt`。可用 `--gpu-weights` 覆盖。核对报告中的显卡、实际后端和回退原因。要严格验证 GPU 姿态推理可选 `gpu`。
- `--batch-size` 范围 1 到 64，默认 16。先用同一段较长的训练视频比较 8、16、32 的处理 FPS。4K 原始帧占用较多内存，两套 GPU 模型也会增加显存消耗。出现显存不足或吞吐下降时减小批次。短片可能由加载和首次推理耗时主导。
- 默认开启 `--fp16` 和 `--pipeline`。CPU 自动关闭半精度。可用 `--no-fp16` 对照精度，用 `--no-pipeline` 关闭并行。侧栏“高级性能”提供相同设置。演示按钮直接使用已知姿态，测试显卡请上传视频后点“开始分析”。
- “姿态推理 FPS”包括预处理、预测和关键点转换。“处理 FPS”按训练帧数除以分析开始至标注 MP4 完成的时间计算，包含模型加载、参考片和可选点评，截止到写入图表及文本报告之前。GPU 利用率也受解码、运动检测、编码和功耗限制影响。

### 精度与标定

```powershell
.venv\Scripts\python -m mtt analyze "训练.mp4" --compute-mode gpu --pose-imgsz 960 --pose-conf 0.35 --ball-imgsz 1280 --ball-conf 0.15 --refine-pose --out out/precise
.venv\Scripts\python -m mtt analyze "训练.mp4" --court-roi 120 287 520 306 --preview-ids 1,2 --max-players 2 --out out/manual
```

默认开启 `--smooth-landmarks` 和 `--ball-roi-zoom`，可用 `--no-smooth-landmarks`、`--no-ball-roi-zoom` 分别关闭。默认关闭 `--refine-pose`。`--ball-device cpu` 可搭配 GPU 姿态和自动球后端。

### 选择球检测器

默认 `--ball-backend auto`。GPU 或混合模式提供 `--ball-weights` 时自动识别 YOLO 检测权重或 TrackNet。未指定权重时自动查找 `models/tt_ball_yolo.pt`。缺少本地权重或自动选择失败时使用 `motion_cpu` 并记录原因。显式指定 GPU 球后端时，`gpu` 模式遇错退出，`hybrid` 回退到帧差检测。显式指定 GPU 球后端时需同时提供本地权重。

```powershell
.venv\Scripts\python -m mtt analyze "训练.mp4" --compute-mode gpu --ball-backend yolo_ball_gpu --ball-weights models/tt_ball_yolo.pt --out out/ball
.venv\Scripts\python -m mtt analyze "训练.mp4" --compute-mode hybrid --no-api-coach --ball-backend tracknet_gpu --ball-weights models/tracknet.onnx --out out/net
```

YOLO 优先使用单类乒乓球检测模型，通用 COCO 的 sports ball 对小球可能漏检。TrackNet 支持三帧 RGB 输入的 TorchScript 或 ONNX 热力图模型，ONNX 需要带 CUDA 的 onnxruntime-gpu。输入输出约定见[架构说明](docs/ARCHITECTURE.md)。

## 计算模式与数据范围

| `--compute-mode` | 姿态计算 | 教练点评 |
| --- | --- | --- |
| `cpu`（默认） | 本地 MediaPipe Pose Landmarker | 本地规则 |
| `gpu` | CUDA 版 torch、ultralytics、`--gpu-weights` 指向本地 COCO 17 点 YOLO Pose 权重，缺失时给出指引 | 本地规则 |
| `api` | 本地 CPU | OpenAI 兼容接口，可回退 |
| `hybrid` | 尝试 GPU，缺少依赖、权重或推理失败时回退 CPU | OpenAI 兼容接口，可回退 |

本地姿态模型路径为 `models/pose_landmarker_full.task`。GPU 对应包和权重为可选项。无权重的帧差球检测在 CPU 运行。可用 `--pose-device cpu` 明确指定姿态设备，Python 接口还支持更换 GPU 后端与球检测器。实际设备、回退原因和每名球员的点评来源保存在报告中。

## API 智能增强、自动测活与纯文本能力提醒

命令行默认关闭关键帧标定和技术精判。教练点评沿用旧行为，在 `api` 和 `hybrid` 模式下默认开启。三个开关可分别关闭。若只需本地分析，在上述模式下同时传入 `--no-api-calibrate --no-api-strokes --no-api-coach`。

| 提供商 | Base URL | 默认模型 | 密钥环境变量 | 默认输入 |
| --- | --- | --- | --- | --- |
| `openai` | `https://api.openai.com/v1` | `gpt-4o-mini` | `OPENAI_API_KEY` | 图片和文本 |
| `sub2api` | 默认留空（零硬编码；按优先级读取显式输入 → `SUB2API_BASE_URL` → 本机 `~/.codex/config.toml` `[model_providers.custom].base_url`，无路径时自动补 `/v1`） | `gpt-6.2-sol` | `SUB2API_API_KEY`（未设时可回退本机 Codex 配置中的 Bearer Token） | 按模型判断 |
| `deepseek` | `https://api.deepseek.com/v1` | `deepseek-chat` | `DEEPSEEK_API_KEY` | 仅文本 |
| `custom` | 用 `--api-base-url` 填写 | 用 `--api-model` 填写 | `MTT_API_KEY` 或 `--api-key-env` 指定 | 按模型判断 |

- **Sub2API 零硬编码与隐私保护**。仓库代码与配置绝不内置任何私有中转域名。选择 `sub2api` 时仅在请求当刻于内存中解析环境变量或本机 `~/.codex/config.toml`（含可选 `http_headers`），任何探测响应、异常信息、日志及导出报告 `metadata` 均严格脱敏，绝不回显真实 URL 或 Token。
- **一键测活与拉取模型列表**。Web Studio（`POST /api/system/api-probe`）与 Streamlit（「测试连接并获取模型列表」）均支持调用 `probe_api_provider(provider, verify_vision=...)` 自动请求 `/v1/models`（服务端不支持 `/models` 时自动回退轻量 `ping` 对话），展示连接延迟、拉取并同步可用模型下拉列表，还支持发送 64×64 轻量测试图实测模型真实传图能力。
- **纯文本无多模态醒目提醒与安全锁定**。当选择 `deepseek`、`deepseek-chat`、`deepseek-reasoner`、`gpt-3.5*`、`o1-mini*`、`codex-auto-review*` 等纯文本模型或传图实测被拒时，界面立即醒目提示无法解锁「API 关键帧台桌与球员看图标定」与「多拍画面三联图视觉技术精判」，并自动禁用关键帧看图标定开关与预览画布上的 API 标定按钮；台桌与球员自动交由本地识别，API 仅执行「15 类技术数值复核（纯文本特征）」与「AI 教练深度点评」。

先在启动程序的环境中配置表中的变量，或在网页选择提供商后使用临时密码框。命令行只传环境变量名。自定义服务须兼容 OpenAI Chat Completions，填写可信 HTTPS 根地址，程序会追加 `/chat/completions`。切换服务时请核对目标地址和密钥所属的服务。

```powershell
# 使用 Sub2API（自动从 SUB2API_BASE_URL / SUB2API_API_KEY 或本机 ~/.codex/config.toml 读取）
.venv\Scripts\python -m mtt analyze "训练.mp4" --compute-mode hybrid --api-provider sub2api --api-calibrate --api-strokes --api-coach --out out/sub2api
# 只上传标定用的少量关键帧，之后本地追踪和分拍
.venv\Scripts\python -m mtt analyze "训练.mp4" --compute-mode hybrid --api-provider openai --api-calibrate --no-api-coach --out out/court
# 视觉标定、逐拍精判和教练点评
.venv\Scripts\python -m mtt analyze "训练.mp4" --compute-mode hybrid --api-calibrate --api-strokes --api-coach --out out/vision
# 本地标定，DeepSeek 只接收逐拍特征与球路摘要
.venv\Scripts\python -m mtt analyze "训练.mp4" --compute-mode api --api-provider deepseek --api-strokes --api-coach --out out/text
```

- **标定**。每个有效机位选取 2～3 张打球画面，压缩并叠加坐标刻度。网页预览时可点“用 API 标定当前帧台桌与球员”，检查球台、球网和对打者编号。画面可能包含旁人。缺少密钥、不支持图像、超时或坐标无效时，程序继续使用本地检测和追踪。
- **技术精判**。视觉模型接收引拍、击球、随挥的球员裁剪图与特征。文本模型仅接收结构化特征。接口拒绝图片时自动转文本，精判失败时保留本地结果。教练点评始终只发送结构化摘要。只想传数值时，可在 Python 中设置 `ApiProviderConfig(vision_capable=False)`。
- **费用与隐私**。标定按机位抽样，逐拍精判的请求量随拍数增加。启用前请确认你有权分享相应画面和数据。程序不会上传整段视频，逐帧姿态与球路追踪在本机完成。实际费用取决于服务商。临时密钥仅在当前会话使用，不进入配置文件、日志或报告。

## 15 类技术与判读

| 类别 | 正手 | 反手 |
| --- | --- | --- |
| 攻球 | 正手攻球 `forehand_drive` | 反手快拨/快撕 `backhand_drive` |
| 拉球 | 正手拉弧圈（前冲、加转）`forehand_loop` | 反手拉弧圈 `backhand_loop` |
| 台内上手 | 正手挑打 `forehand_flick` | 反手拧拉 `backhand_flick` |
| 快速发力 | 正手扣杀 `forehand_smash` | 反手弹击 `backhand_smash` |
| 搓球 | 正手搓球（摆短、劈长）`forehand_push` | 反手搓球 `backhand_push` |
| 发球 | 正手发球 `forehand_serve` | 反手发球 `backhand_serve` |

另有削球 `chop`、防弧圈/挡球 `block`、放高球 `lob`。无法归类时保留 `unknown` 或 `other`。括号中的变化共用同一技术编码。

本地规则综合台面位置、腕部轨迹、挥拍仰角、球路与回合顺序。二维投影无法稳定观测拍面和真实旋转。远台遮挡、缺球和运动模糊都可能造成误判。置信度用于选择需要复看的拍次，未经实拍数据校准。

旧字段 `Stroke.label` 继续用于正反手模板对比。逐拍查看 `technique_zh`、`technique_confidence`、`technique_evidence` 和 `technique_advice`，`technique_source` 分别标记本地规则 `local_rules`、视觉精判 `api_vision` 或文本精判 `api_text`。球台标定来源单独记录在各机位的 `court.source`。

网页在“API 智能增强”中选择“自动判断”“仅文本”或“支持图片”。手动校正台框或球网时优先使用本地校正。标定请求遭到图片能力拒绝后，同一次分析的后续机位改用本地标定。视觉精判每批最多 5 拍，文本精判每批最多 32 拍。

Python 调用也可以单独启用精判。下面的配置从环境变量 `DEEPSEEK_API_KEY` 读取密钥。

```python
from mtt import ApiProviderConfig, ComputeConfig, analyze_video

config = ComputeConfig(mode="hybrid", api_provider=ApiProviderConfig("deepseek"),
                       enable_api_stroke_refiner=True, enable_api_coach=False)
report = analyze_video("训练.mp4", "out/text", compute_config=config)
for player in report.players:
    for stroke in player.strokes:
        print(player.player_id, stroke.impact_frame, stroke.technique_zh, stroke.technique_evidence)
```

## 输出与解读

| 文件 | 内容 |
| --- | --- |
| `annotated.mp4` | 无声标注视频，显示球台与网线、球员编号和骨架、衣着模板锁定标志 LOCK、拍次、阶段、肘角、球拖尾、过网 NET、弹台 BOUNCE、触拍 HIT、估算均速与旋转趋势 |
| `report.html`、`report.md` | 设备、球路摘要、分球员图表、逐拍指标、误差和建议。请保留同目录图片与视频 |
| `report.json` | `court` 保存台网与站位区，`ball.diagnostics` 保存球检测统计，`players` 包含分球员结果，`ball` 包含逐帧球心、预测标志、标定、事件、均速和旋转依据 |
| `metrics.csv`、`metrics.png` | 首位选中球员的 UTF-8 BOM 逐拍表和图表，CSV 中球速和旋转为全片摘要 |
| `player_2_metrics.csv`、`player_2_metrics.png` 等 | 其余选中球员各自的指标和图表，文件名按实际编号生成 |

兼容旧读取方式，JSON 顶层的 `strokes`、`metrics`、`comparison` 和 `comparisons` 保留首位选中球员的数据。帧号和片段内下标从 0 开始，界面拍次从 1 开始。`raw_impact_frame` 是腕速峰值，`impact_frame` 是最终采用的帧。只有真实观测的球路折返点足够接近持拍手时才标记 `ball_contact`，其他情况保留 `wrist_peak`。

| 指标 | 定义 |
| --- | --- |
| 肘角、膝角 | 持拍侧肩肘腕、髋膝踝的起始值、击球值和全拍极差 |
| 肩髋扭转、腕速、引拍时长 | 肩髋线锐夹角峰值、归一化腕速峰值、引拍开始到最终击球帧的秒数 |
| 重心起伏、左右转移 | 双髋中心纵、横坐标的全拍极差 |
| 躯干前倾、双肩倾斜 | 击球帧肩中点与髋中点连线相对竖直轴、肩线相对水平轴的锐角 |
| 步法跨距、击球位置 | 击球帧双踝水平距离、持拍腕相对肩髋中心的有符号水平和垂直偏移 |
| 踝角、腕角 | 持拍侧膝踝脚尖、肘腕食指（缺失时尝试小指）的夹角 |

水平、垂直量分别按画面宽、高归一化。角度按二维像素比例计算，遮挡缺测显示为 —。模板曲线为练习示例，未用教练样本标定。DTW 只比较共同有效的特征，髋部坐标减去起始位置，归一化误差越小表示越接近参考。不同机位和缺测条件下不宜直接排名。

球检出率为主轨实测帧数除以总帧数，含 ROI 找回和运动补检，不含灰色标出的插值点。各类剔除数按候选计数。高检出率也可能包含误检，建议对照标注视频复查。CPU 使用三帧差分和白色、橙色小圆斑。过网高度按球心相对网顶计算，正值表示高于网顶。按球台长 2.74 m 换算平面速度和高度。旋转依据飞行加速度、弹台前后速度与角度、触拍附近腕部方向估算，输出上旋、下旋、侧旋、无明显旋转或未知。结果仅反映全片二维趋势，无法测得转速。透视、运动模糊、白色背景和遮挡均会影响精度，建议逐帧复看。

## 测试与扩展

```powershell
.venv\Scripts\python -m pytest -q
```

离线测试包含本地模型、合成视频、多人关联、关节、球路、触拍、CLI、Streamlit 交互和模拟 HTTP 请求。后端接口、数据约定与估计方法见[架构说明](docs/ARCHITECTURE.md)。
