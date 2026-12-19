# MTT V6 Web Studio 前后端接口契约（WEB_API_CONTRACT）

## V7 裁剪与多帧标定

视频播放器始终使用原片全画幅坐标。分析请求可在 `clip_config.crop_rect` 传入
`[x1, y1, x2, y2]`，服务端校验边界并把宽高对齐到偶数，算法帧和导出视频均直接使用
裁剪后的画布。`table_polygon`、`net_polygon`、球员框以及关键帧中的所有点仍使用原片像素，
进入算法前统一减去裁剪框左上角。

`POST /api/jobs/analyze` 可附带 `calibration_keyframes` 数组。每个元素包含
`frame_index`、`time_sec`、可选 `scene_id`、`source`、有序四点 `table_polygon` 与
`net_polygon`、`selected_player_ids`、`player_boxes` 和 `handedness`。台面点顺序固定为
左远、右远、右近、左近，球网点顺序固定为网顶左、网顶右、网底右、网底左。固定机位的
多个关键帧逐顶点取中位数，移动机位按最近帧选择。

`POST /api/videos/{video_id}/preview-multi` 可在当前选区均匀抽取三帧，返回可直接放入
`calibration_keyframes` 的预览记录。旧的单帧 `preview_anchor` 请求保持兼容。

本文件为 `mtt/web/server.py`（后端）与 `mtt/web/static/`（前端单页工作台）的唯一精确 JSON / HTTP 契约。前后端必须严格按以下路径和字段名对齐。

## 1. 静态资源与首页
- `GET /` → 返回 `mtt/web/static/index.html`（`text/html; charset=utf-8`）
- `GET /static/{path}` → 托管 `mtt/web/static/` 下的 `styles.css`、`app.js` 等静态资源

## 2. 系统、RTX 5070 Ti 实时遥测与 API 智能探测
- `GET /api/system/gpu` → `200 OK`
```json
{
  "cuda_available": true,
  "recommended_mode": "hybrid",
  "nvenc_available": true,
  "ffmpeg_available": true,
  "gpu": {
    "available": true,
    "name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
    "gpu_util": 42.0,
    "encoder_util": 18.0,
    "decoder_util": 0.0,
    "memory_used_mb": 1240.5,
    "memory_total_mb": 12227.0,
    "power_w": 68.4,
    "power_limit_w": 105.0,
    "temperature_c": 61
  }
}
```
（无 NVIDIA 独显时 `gpu.available = false`，其余数值为 `0` 或 `null`，绝不抛 500）

- `POST /api/system/api-probe` → `200 OK`（探测 API 连通性、拉取可用模型列表、判定多模态/纯文本能力，响应绝不回显真实 URL 或密钥）
请求 JSON：
```json
{
  "api_provider": {
    "provider": "sub2api",
    "base_url": "",
    "model": "gpt-6.2-sol",
    "api_key_env": "SUB2API_API_KEY",
    "vision_capable": null
  },
  "api_key": "",
  "verify_vision": false
}
```
响应 JSON：
```json
{
  "connected": true,
  "latency_ms": 128.4,
  "local_config_detected": true,
  "models": ["gpt-6.2-sol", "deepseek-chat"],
  "selected_model": "gpt-6.2-sol",
  "supports_vision": true,
  "model_capabilities": {
    "gpt-6.2-sol": {"vision": true},
    "deepseek-chat": {"vision": false}
  },
  "unlocked_features": [
    "API 关键帧台桌与球员看图标定",
    "多拍画面三联图视觉技术精判",
    "15 类技术数值复核",
    "AI 教练深度点评"
  ],
  "locked_features": [],
  "vision_warning": null,
  "error": null
}
```
（当 `supports_vision == false` 时，`locked_features` 返回被锁定的两项看图功能，`vision_warning` 返回明确的纯文本能力提醒文案；当 `verify_vision == true` 时发送 64×64 轻量测试图实测图像输入，若服务端拒绝图片则自动将 `supports_vision` 置为 `false`）

## 3. 视频注册、Range 原片预览流与单帧抽取
- `POST /api/videos/upload`（`multipart/form-data`，字段 `file`；可选附加 `role=reference`）→ `200 OK`
- `POST /api/videos/open-local`（JSON `{"path": "C:/path/to/train.mp4"}`）→ `200 OK`（零拷贝注册本机已有视频文件）
两者均返回统一的视频元数据对象：
```json
{
  "video_id": "v_9f8a...",
  "filename": "train.mp4",
  "width": 1920,
  "height": 1080,
  "fps": 30.0,
  "frame_count": 14346,
  "duration_sec": 478.2,
  "stream_url": "/api/videos/v_9f8a.../stream"
}
```
- `GET /api/videos/{video_id}/stream`
  - 完整支持 HTTP `Range: bytes=start-end`，返回 `206 Partial Content`、`Accept-Ranges: bytes`、`Content-Range: bytes start-end/total`、`Content-Length`、`Content-Type: video/mp4`（无 Range 时返回 `200 OK`）。
- `GET /api/videos/{video_id}/frame?frame=120`（或 `?time_sec=4.0`）→ 返回 `image/jpeg` 单帧画面。

## 4. 任意帧台网识别、API 标定与候选球员预览
- `POST /api/videos/{video_id}/preview`
请求 JSON：
```json
{
  "frame_index": 120,
  "time_sec": null,
  "scene_id": 1,
  "start_sec": 0.0,
  "end_sec": 478.2,
  "use_api_calibration": false,
  "court_roi": null,
  "table": {"net_x": null, "net_top_y": null, "table_y": null},
  "compute_config": {"mode": "hybrid", "max_players": 2},
  "api_provider": {"provider": "openai", "base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini", "api_key_env": "OPENAI_API_KEY", "vision_capable": null},
  "api_key": ""
}
```
响应 JSON：
```json
{
  "frame_index": 120,
  "time_sec": 4.0,
  "width": 1920,
  "height": 1080,
  "preview_image_url": "/api/previews/p_1234.jpg",
  "court": {
    "source": "local",
    "source_label": "本地自动识别",
    "confidence": 0.78,
    "table_bbox": [320.0, 520.0, 1580.0, 680.0],
    "table_polygon": [[410.0, 520.0], [1490.0, 520.0], [1580.0, 680.0], [320.0, 680.0]],
    "net_line": [[950.0, 470.0], [950.0, 680.0]],
    "net_x": 950.0,
    "net_top_y": 470.0,
    "table_y": 560.0
  },
  "players": [
    {"player_id": 1, "bbox": [210.0, 310.0, 460.0, 890.0], "handedness": "right", "clothing_locked": true},
    {"player_id": 2, "bbox": [1410.0, 300.0, 1680.0, 880.0], "handedness": "right", "clothing_locked": true}
  ],
  "notice": null
}
```

## 5. 异步任务与 `0% ~ 100%` 实时百分比进度（扫描 / 分析 / 合成演示）
- `POST /api/jobs/scan`
请求 JSON：
```json
{
  "video_id": "v_9f8a...",
  "clip_config": {
    "start_sec": 0.0,
    "end_sec": 120.0,
    "preset": "doubles_training",
    "skip_mode": "smart",
    "export_mode": "compact",
    "scene_mode": "all_valid",
    "detect_scene_cuts": true
  }
}
```
- `POST /api/jobs/analyze`
请求 JSON：
```json
{
  "video_id": "v_9f8a...",
  "reference_video_id": null,
  "template": "auto",
  "target_players": "all",
  "track_ball": true,
  "enable_reid": true,
  "selected_player_ids": [1, 2],
  "preview_frame_index": 120,
  "table": {"net_x": null, "net_top_y": null, "table_y": null},
  "clip_config": {
    "start_sec": 12.5,
    "end_sec": 95.0,
    "preview_sec": 16.0,
    "preset": "doubles_training",
    "skip_mode": "smart",
    "export_mode": "compact",
    "scene_mode": "all_valid",
    "detect_scene_cuts": true,
    "selected_rallies": [1, 3]
  },
  "compute_config": {
    "mode": "hybrid",
    "batch_size": 16,
    "use_fp16": true,
    "use_pipeline": true,
    "max_players": 2,
    "smooth_landmarks": true,
    "refine_pose": false,
    "ball_roi_zoom": true,
    "pose_imgsz": 960,
    "pose_conf": 0.35,
    "ball_imgsz": 1280,
    "ball_conf": 0.15,
    "court_roi": null,
    "encoder_preference": "auto",
    "enable_api_calibration": false,
    "enable_api_stroke_refiner": false,
    "enable_api_coach": false,
    "api_provider": {"provider": "openai", "base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini", "api_key_env": "OPENAI_API_KEY", "vision_capable": null}
  },
  "api_key": ""
}
```
- `POST /api/jobs/demo`（可选 JSON `{"target_players": "all", "track_ball": true}`）
以上三个创建任务接口立即返回 `200 OK`：
```json
{"job_id": "j_88ac...", "kind": "analyze", "status": "running"}
```

- `GET /api/jobs/{job_id}` → 实时查询任务进度与结果（前端每 350~500ms 轮询）：
```json
{
  "job_id": "j_88ac...",
  "kind": "analyze",
  "status": "running",
  "progress": {
    "percent": 64.2,
    "stage": "GPU 姿态与球路推理",
    "message": "已处理 1540 / 2400 帧 · 92.4 FPS",
    "current": 1540,
    "total": 2400,
    "fps": 92.4,
    "eta_sec": 9.3
  },
  "elapsed_sec": 18.5,
  "error": null,
  "scan_result": null,
  "report": null
}
```
  - 当 `kind == "scan"` 且 `status == "succeeded"` 时，`progress.percent = 100.0`，`scan_result` 返回：
    ```json
    {
      "recommended_preview_frame": 120,
      "recommended_preview_sec": 4.0,
      "kept_ratio": 0.48,
      "skipped_idle_sec": 32.4,
      "warnings": [],
      "scenes": [{"scene_id": 1, "start_frame": 0, "end_frame": 900, "start_sec": 0.0, "end_sec": 30.0, "kind": "playing", "has_table": true, "table_confidence": 0.81, "representative_frame": 120, "is_primary": true, "identity_ambiguous": false}],
      "rallies": [{"rally_id": 1, "scene_id": 1, "start_frame": 90, "end_frame": 360, "start_sec": 3.0, "end_sec": 12.0, "status": "confirmed", "selected": true, "activity_score": 0.78, "reason": "有效对打"}]
    }
    ```
  - 当 `kind in ("analyze", "demo")` 且 `status == "succeeded"` 时，`progress.percent = 100.0`，`report` 返回完整结构化报告：
    - 包含 `dataclass_to_dict(analysis_report)` 的全部字段（`fps`, `frame_count`, `players`, `strokes`, `metrics`, `ball`, `scenes`, `rallies`, `clip_summary`, `metadata`, `stage_timings`），并额外附加前端直连 URLs 与便捷视图数据：
      - `urls`: `{"annotated_video": "/api/jobs/{jid}/files/annotated_video", "html": "/api/jobs/{jid}/files/html", "markdown": "/api/jobs/{jid}/files/markdown", "json": "/api/jobs/{jid}/files/json", "csv": "/api/jobs/{jid}/files/csv", "chart": "/api/jobs/{jid}/files/chart"}`
      - `overview_lines`: `overview(report)` 字符串列表
      - `players_view`: 每个球员包含 `player_id`, `coach`, `strokes`（每拍含 `stroke_number`, `label`, `technique`, `technique_zh`, `technique_confidence`, `technique_source_label`, `technique_evidence`, `technique_advice`, `impact_source`, `raw_impact_frame`, `impact_frame`, `orig_start_sec`, `orig_impact_sec`, `orig_end_sec`, `export_start_sec`, `export_impact_sec`, `export_end_sec`, `comparison_lines`, `phase_distances`, `feature_distances`）, `metric_rows`（`metric_table` 行列表）, `technique_distribution`（`technique_distribution_table` 行列表）, `csv_url`, `chart_url`。
- `POST /api/jobs/{job_id}/cancel` → `{"job_id": "...", "status": "cancelled"}`
- `GET /api/jobs/{job_id}/files/{kind}` → `annotated_video` 支持 HTTP `Range` (`206 Partial Content`) 原生流式播放与下载；其余类型（`html`, `markdown`, `json`, `csv`, `chart`, `player_1_csv`, `player_2_csv` 等）提供对应 MIME 下载/展示。
