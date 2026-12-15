# MTT 乒乓球动作分析

MTT 在本机分析单人训练 MP4，输出骨架标注、分拍、正反手分类、逐拍指标、动态时间规整（DTW）对比和中文改进建议。建议先运行演示，再用固定机位拍摄一段全身入镜、持拍手清晰可见的视频。尽量让训练视频与参考视频的角度和取景一致。

## 运行环境

在项目根目录用 PowerShell 运行。当前环境为 Windows、Python 3.13.5，使用已有的 `.venv` 和 `requirements.lock.txt`。MediaPipe 1.4.0 通过 Tasks 的 Pose Landmarker 读取 `models/pose_landmarker_full.task`。OpenCV 负责视频编解码，NumPy 和 SciPy 处理运动信号，Matplotlib 绘图，Streamlit 提供网页界面。分析过程无需下载数据或模型。

## 快速开始

### 离线演示

```powershell
.venv\Scripts\python -m mtt demo --out out_demo
```

打开 `out_demo/report.html` 查看结果，再用本地播放器打开 `out_demo/annotated.mp4`。演示生成 90 帧、30 FPS 的合成视频 `demo.mp4`，直接使用已知关键点完成分拍、分类、指标和模板对比。预期顺序为正手攻、反手攻、正手攻。把这个简笔人视频交给真实姿态模型重新识别，可能漏检或误检。

### 分析训练视频

把示例路径替换为本地文件路径。每次分析建议使用不同的输出目录，同名结果会被覆盖。

```powershell
.venv\Scripts\python -m mtt analyze "训练.mp4" --out out/auto
.venv\Scripts\python -m mtt analyze "训练.mp4" --template forehand --out out/forehand
.venv\Scripts\python -m mtt analyze "训练.mp4" --template backhand --out out/backhand
.venv\Scripts\python -m mtt analyze "训练.mp4" --ref "教练.mp4" --out out/reference
```

- 默认 `--template auto` 按每拍类别选择内置模板，其他动作跳过对比。
- 指定 `forehand` 或 `backhand` 会让所有拍与该模板对比，适合单一动作练习。
- `--ref` 与 `--template` 互斥。参考视频走同一套姿态和分拍流程，每拍与参考视频中第一拍同类动作比较。没有匹配时保留指标并明确提示。
- 没有检测到人体或有效挥拍时仍可查看标注视频与空报告。请优先检查光照、画面遮挡、手腕可见性和拍摄距离。

### 本地网页

```powershell
.venv\Scripts\python -m streamlit run app.py
```

打开终端显示的本机地址，通常为 `http://127.0.0.1:8501`。从侧栏上传 MP4，选择对比方式，点击“开始分析”。也可直接点击“运行合成演示”。在“逐拍复盘”切换拍次查看建议、阶段和关节误差。按 Ctrl+C 停止服务。

项目配置只监听本机地址并关闭使用统计。每次运行在 `out/streamlit/<随机目录>/` 保存上传原片和结果，使用完毕后可自行清理。界面用 WebM 预览，如本机编码器不支持 VP8，可下载 MP4 播放。

## 输出与解读

| 文件 | 内容 |
| --- | --- |
| `annotated.mp4` | 无声标注视频，显示骨架、时间、拍次、类别、阶段及肘角 |
| `report.html`、`report.md` | 统计、各拍指标、阶段误差和中文建议，和图表、标注视频放在同一目录查看 |
| `metrics.png` | 逐拍腕速峰值、击球肘角和膝角 |
| `report.json` | 帧数、阶段区间、逐帧特征、对齐路径、逐拍对比和文件清单 |
| `metrics.csv` | 每拍一行，含各项指标及序列，采用带 BOM 的 UTF-8 |

拍次在界面上从 1 开始。JSON 中的帧号、`stroke_index` 和 DTW 片段内下标从 0 开始。视频标签 `backswing`、`impact`、`follow_through` 分别表示引拍、估计击球和随挥。击球帧来自手腕速度峰值，可能与实际触球有偏差。

| 指标 | 计算方式 |
| --- | --- |
| 肘角 | 持拍侧肩、肘、腕夹角，报告起始、击球和全拍变化范围 |
| 肩髋扭转 | 画面中肩线与髋线的锐夹角峰值，仅作为转腰的二维近似 |
| 腕速 | 归一化画面坐标每秒的峰值，受取景距离影响 |
| 引拍时长 | 从峰前低速位置至估计击球帧的秒数 |
| 重心起伏 | 双髋中心纵坐标的极差，占画面高度的比例 |
| 膝角 | 持拍侧髋、膝、踝夹角，报告起始、击球和全拍变化范围 |

角度计算考虑画面宽高比。可见度不足的点按缺失处理，某项有效样本不足七成时留空。分拍和正反手判断采用运动规则，侧身、多人、遮挡、快速连续挥拍和镜头晃动可能影响结果。

内置 JSON 提供示例曲线，尚未经教练样本标定。DTW 先将髋高转换为相对起点的变化，用各特征的提示阈值缩放数据，再共同寻找对齐路径。报告按原单位给出对齐后的平均绝对误差，引拍时长单独比较。归一化距离为各项误差除以各自阈值后的平均值，越小越接近参考。不同机位或可用特征不同的结果不宜直接排名。建议用于逐拍复盘。

## 代码与测试

`mtt/pipeline.py` 串联姿态与视频（`pose.py`、`video.py`）、分拍与分类（`segmentation.py`）、指标（`metrics.py`）、模板对比（`comparison.py`、`templates/`）及报告（`reporting.py`）。数据结构见 `models.py`，接口约定见 [架构说明](docs/ARCHITECTURE.md)。

新后端通过 `register_pose_backend(name, factory)` 注册，再调用 `analyze_video(..., backend=name)`。每个视频创建独立实例，接收 BGR 帧和毫秒时间戳，返回按 MediaPipe 33 点顺序组织的 `PoseFrame` 或 `None`，结束时调用 `close()`。自定义分类器实现 `StrokeClassifier.classify`，通过 `SegmentationConfig(classifier=...)` 传给 `segment_strokes`。

```powershell
.venv\Scripts\python -m pytest -q
```

测试覆盖合成关键点、视频读写、本地模型空帧推理、正反手与其他动作、缺失帧、六类指标、DTW、报告、CLI 和 Streamlit 交互。无需联网或真人素材。

## 后续规划

- 使用标定或多机位数据探索 3D 人体姿态重建。
- 引入球轨迹跟踪与旋转估计，校核触球时刻。
- 为实时摄像头分析设计低延迟推理与反馈。
