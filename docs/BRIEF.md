# MTT（乒乓球动作分析程序）项目需求简报（BRIEF）

## 1. 项目背景与网上调研结论
开源社区与学术界在乒乓球动作分析上的主流技术路线如下：
1. **姿态估计**：
   - 2D 关键点提取：MediaPipe Pose Landmarker、YOLO-pose、RTMPose。
   - 3D 姿态提升（拓展方向）：如 `cogsys-tuebingen/tt3d`（RTMPose + MotionBERT 3D）、`KieDani/UpliftingTableTennis`（ViTPose + 3D 轨迹/旋转估计）。
2. **击球分段与动作分类**：
   - 参考 `Adilmp/table-tennis-stroke-api`（MediaPipe + FastAPI）、`rodosingh/Table-Tennis-Shot-Classification-Using-OpenPose`（关键点序列 + 分类器）。
   - 常用做法是基于手腕速度峰值切分每一拍（引拍 → 击球 → 随挥），结合关键点运动轨迹/相对位置做正手攻、反手攻等分类。
3. **生物力学指标与动作对比**：
   - 参考 `amitfld/Table-Tennis-Analyzer`（YOLO + 运动追踪/热力图）、`rexliuser/sports_pose_scripts`（学员与教练模板姿态对比）。
   - 通过 DTW（动态时间规整）将学员单拍关键点/关节角序列与标准动作模板对齐，计算分关节误差并生成可执行的改进建议。

## 2. 产品范围（MVP）
本地 Python 程序。输入一段乒乓球训练视频（`.mp4`），输出完整分析结果：
1. **骨架叠加标注视频**：在原视频上绘制人体骨架、击球片段标签与关键角度提示，导出标注视频。
2. **击球分段与动作分类**：基于手腕速度峰值自动切分每一拍，将每拍分类为 `forehand`（正手攻）/ `backhand`（反手攻）/ `other`（其他）（规则分类为主，可预留轻量分类器接口）。
3. **每拍关键生物力学指标**：
   - 肘关节角度（引拍/击球瞬时及变化范围）
   - 肩髋扭转角（转腰幅度）
   - 手腕峰值速度
   - 引拍到击球的时长
   - 重心起伏（髋部中心垂直位移）
   - 膝关节角度（屈膝缓冲与发力）
4. **模板 DTW 对比与中文建议**：支持与参考模板（另一段标准动作视频，或内置标准动作 JSON 模板）进行 DTW 对齐对比，按关节/阶段给出差异量化与中文改进建议。
5. **报告生成**：导出包含统计摘要与可视化图表的 HTML 和 Markdown 报告，以及结构化 JSON/CSV 指标文件。
6. **本地交互界面与 CLI**：
   - CLI：`python -m mtt analyze video.mp4 --ref ref.mp4 --out out/`（以及无真实视频时可完整跑通的 `python -m mtt demo`）。
   - Streamlit 本地 Web 界面（`app.py`）：上传视频、选择参考模板、触发分析并展示视频、图表与改进建议。

### 姿态后端设计
- 姿态估计后端必须做成**可插拔抽象接口**。
- **默认后端**：MediaPipe Pose Landmarker（模型文件已预置在 `models/pose_landmarker_full.task`）。
- 支持扩展/替换其他后端（如 YOLO-pose 等），并在设计中预留后端注册机制。

### MVP 明确排除项（不在本次实现范围内，可在 README 中标为后续规划）
- 3D 人体姿态重建
- 乒乓球轨迹追踪与旋转估计
- 实时摄像头流分析
- 依赖 `mmcv` / `mmpose` 的重型方案

## 3. 已安装环境与依赖
- 运行环境：Windows，Python 3.13.5，虚拟环境位于 `.venv/`（不要修改或重装）。
- 已锁定的依赖见 `requirements.lock.txt`（包含 `mediapipe`、`opencv-python`、`numpy`、`scipy`、`pandas`、`matplotlib`、`streamlit`、`pytest`、`jinja2`）。
- 预下载模型：`models/pose_landmarker_full.task`（MediaPipe `1.4.0` 已移除 `mp.solutions`，请使用 `mediapipe.tasks.python.vision.PoseLandmarker` 加载该 `.task` 文件）。
- **注意**：执行环境不可联网，禁止执行 `pip install` 或联网下载任何权重/数据。

## 4. 团队分工与架构要求
- **主控/架构师（`gpt-6.3-astra`）**：负责整体架构设计、编写 `docs/ARCHITECTURE.md`（明确包结构 `mtt/`、统一关键点标准及映射、核心数据结构如 `PoseSequence`/`Stroke`/`StrokeMetrics`/`ComparisonResult` 等与模块接口）、提交接口桩代码、调度至少 4 个 `sol_worker`（`gpt-6.2-sol`）子 Agent 并行开发各独立模块（文件不重叠）、最终集成、补充端到端测试、修复冲突并撰写中文 `README.md`。
- **建议并行子模块划分**：
  1. 姿态提取后端（可插拔接口 + MediaPipe Pose Landmarker 实现 + 视频读写与骨架叠加渲染）
  2. 击球分段与动作分类（手腕速度峰值检测、阶段切分、正手/反手/其他分类）
  3. 生物力学指标计算 + DTW 模板对比 + 内置 JSON 标准模板 + 中文改进建议规则
  4. HTML/Markdown 报告与图表生成 + Streamlit UI（`app.py`） + CLI（`mtt/__main__.py`）

## 5. 验收标准
1. `.venv\Scripts\python -m pytest -q` 全部测试通过（包含使用合成关键点数据的端到端测试，不依赖真实视频或外部网络）。
2. `python -m mtt demo`（或使用合成测试视频运行 `python -m mtt analyze`）可成功跑通完整流程，在输出目录生成标注视频、HTML/Markdown 报告、图表与指标 JSON/CSV。
3. `streamlit run app.py` 可正常无报错启动。
4. 保持 `.codex/`、`.venv/`、`requirements.lock.txt`、`docs/BRIEF.md` 未被修改，且不执行 `git commit`。
