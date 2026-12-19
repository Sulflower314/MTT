"""V6 Sub2API 零硬编码解析、API 测活拉取模型、Web Studio 全链路与源码隐私护栏测试。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
import pytest
import requests
from starlette.testclient import TestClient

from mtt import (
    ApiProviderConfig,
    ComputeConfig,
    FrameSpan,
    __main__ as cli,
    api_calibration,
    api_key_scope,
    infer_model_vision,
    pipeline,
    probe_api_provider,
    video,
)
from mtt.web.server import create_app

VIRTUAL_RELAY_ROOT = "https://relay.example.test"
VIRTUAL_RELAY_ENV = "https://env-relay.example.test"


def _mock_http_response(status_code: int, payload: dict) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp._content = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return resp


def test_sub2api_zero_hardcode_and_memory_resolution(workspace, monkeypatch):
    """验证 sub2api 默认零硬编码 URL、优先级解析、/v1 自动补齐、http_headers 合并与零泄露。"""
    monkeypatch.delenv("SUB2API_BASE_URL", raising=False)
    monkeypatch.delenv("SUB2API_API_KEY", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: workspace))

    provider = ApiProviderConfig(provider="sub2api")
    assert provider.base_url == ""
    assert provider.model == "gpt-6.2-sol"
    assert provider.api_key_env == "SUB2API_API_KEY"
    assert provider.supports_vision is True

    # 无环境变量且无 ~/.codex/config.toml 时提示缺少 Base URL
    missing = probe_api_provider(provider)
    assert missing["connected"] is False
    assert missing["local_config_detected"] is False
    assert "SUB2API_BASE_URL" in missing["error"]

    # 伪造临时 ~/.codex/config.toml（仅使用虚拟测试域名与随机令牌）
    codex_dir = workspace / ".codex"
    codex_dir.mkdir(parents=True, exist_ok=True)
    codex_token = "tok_" + uuid4().hex
    actor_secret = "actor_" + uuid4().hex
    (codex_dir / "config.toml").write_text(
        f'[model_providers.custom]\n'
        f'base_url = "{VIRTUAL_RELAY_ROOT}"\n'
        f'experimental_bearer_token = "{codex_token}"\n'
        f'[model_providers.custom.http_headers]\n'
        f'x-openai-actor-authorization = "{actor_secret}"\n',
        encoding="utf-8",
    )

    seen_get: list[tuple[str, dict]] = []
    seen_post: list[tuple[str, dict, tuple]] = []

    def fake_get(url, **kwargs):
        seen_get.append((url, dict(kwargs.get("headers") or {})))
        return _mock_http_response(200, {
            "object": "list",
            "data": [
                {"id": "gpt-6.2-sol"},
                {"id": "deepseek-chat"},
                {"id": "codex-auto-review"},
            ],
        })

    def fake_post(url, **kwargs):
        seen_post.append((url, dict(kwargs.get("headers") or {}), kwargs.get("timeout")))
        # 故意在模型回复中混入敏感 URL、Bearer Token 与 Header 值，验证返回前全部脱敏
        echo = f"pong {VIRTUAL_RELAY_ROOT} {codex_token} {actor_secret}"
        return _mock_http_response(200, {
            "choices": [{"message": {"content": echo}}],
        })

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests, "post", fake_post)

    # 1) 从伪造 config.toml 解析无路径域名，自动规范化为 /v1/models 与 /v1/chat/completions
    probe = probe_api_provider(provider)
    assert probe["connected"] is True
    assert probe["local_config_detected"] is True
    assert probe["models"] == ["gpt-6.2-sol", "deepseek-chat", "codex-auto-review"]
    assert seen_get[-1][0] == f"{VIRTUAL_RELAY_ROOT}/v1/models"
    assert seen_get[-1][1]["Authorization"] == f"Bearer {codex_token}"
    assert seen_get[-1][1]["x-openai-actor-authorization"] == actor_secret

    reply = api_calibration.chat_completion(provider, [{"role": "user", "content": "ping"}])
    assert seen_post[-1][0] == f"{VIRTUAL_RELAY_ROOT}/v1/chat/completions"
    assert seen_post[-1][1]["x-openai-actor-authorization"] == actor_secret
    assert VIRTUAL_RELAY_ROOT not in reply
    assert codex_token not in reply
    assert actor_secret not in reply

    # 实例本身与序列化绝不持久化本机私密地址或 Token
    assert provider.base_url == ""
    serialized_probe = json.dumps(probe, ensure_ascii=False)
    for secret in (VIRTUAL_RELAY_ROOT, codex_token, actor_secret):
        assert secret not in serialized_probe
        assert secret not in repr(provider)

    # 2) 环境变量优先级高于 config.toml；带图片请求超时提升到 (5, 75)
    env_token = "env_" + uuid4().hex
    monkeypatch.setenv("SUB2API_BASE_URL", VIRTUAL_RELAY_ENV + "/v1/")
    monkeypatch.setenv("SUB2API_API_KEY", env_token)
    img_msg = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "check"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ"}},
        ],
    }]
    api_calibration.chat_completion(provider, img_msg)
    assert seen_post[-1][0] == f"{VIRTUAL_RELAY_ENV}/v1/chat/completions"
    assert seen_post[-1][1] == {"Authorization": f"Bearer {env_token}"}
    assert seen_post[-1][2] == (5, 75)

    # 3) 请求异常时绝不泄露本机地址或密钥
    monkeypatch.delenv("SUB2API_BASE_URL", raising=False)
    monkeypatch.delenv("SUB2API_API_KEY", raising=False)
    monkeypatch.setattr(requests, "post", Mock(side_effect=requests.ConnectionError(VIRTUAL_RELAY_ROOT + codex_token)))
    with pytest.raises(api_calibration.ApiError) as exc_info:
        api_calibration.chat_completion(provider, [{"role": "user", "content": "ping"}])
    assert VIRTUAL_RELAY_ROOT not in str(exc_info.value)
    assert codex_token not in str(exc_info.value)


def test_probe_api_provider_and_http_route_capabilities(workspace, monkeypatch):
    """验证 /v1/models 探测、404 回退、多模态解锁 vs 纯文本锁定提醒以及 verify_vision 传图被拒降级。"""
    assert infer_model_vision("openai", "gpt-4o-mini") is True
    assert infer_model_vision("sub2api", "gpt-6.2-sol") is True
    assert infer_model_vision("deepseek", "any-model") is False
    assert infer_model_vision("sub2api", "deepseek-reasoner") is False
    assert infer_model_vision("openai", "gpt-3.5-turbo") is False
    assert infer_model_vision("openai", "o1-mini") is False
    assert infer_model_vision("sub2api", "codex-auto-review") is False
    assert infer_model_vision("deepseek", "deepseek-chat", explicit=True) is True

    app = create_app(workspace / "web_probe")
    client = TestClient(app)
    temp_key = "sk_" + uuid4().hex

    def mock_get_ok(url, **kwargs):
        assert url == f"{VIRTUAL_RELAY_ROOT}/v1/models"
        assert kwargs["headers"]["Authorization"] == f"Bearer {temp_key}"
        assert kwargs["allow_redirects"] is False
        return _mock_http_response(200, {
            "data": [
                {"id": "gpt-6.2-sol"},
                {"id": "gpt-6.2-sol"},  # 重复项应去重
                {"id": "deepseek-chat"},
            ],
        })

    monkeypatch.setattr(requests, "get", mock_get_ok)

    # 1) 多模态模型连接成功：4 项能力全解锁，无锁定警告
    res = client.post("/api/system/api-probe", json={
        "api_provider": {"provider": "sub2api", "base_url": VIRTUAL_RELAY_ROOT, "model": "gpt-6.2-sol"},
        "api_key": temp_key,
        "verify_vision": False,
    })
    assert res.status_code == 200
    body = res.json()
    assert body["connected"] is True
    assert isinstance(body["latency_ms"], (int, float)) and body["latency_ms"] >= 0
    assert body["models"] == ["gpt-6.2-sol", "deepseek-chat"]
    assert body["selected_model"] == "gpt-6.2-sol"
    assert body["supports_vision"] is True
    assert body["model_capabilities"] == {
        "gpt-6.2-sol": {"vision": True},
        "deepseek-chat": {"vision": False},
    }
    assert len(body["unlocked_features"]) == 4
    assert body["locked_features"] == []
    assert body["vision_warning"] is None
    assert body["error"] is None
    assert temp_key not in res.text and VIRTUAL_RELAY_ROOT not in res.text

    # 2) 纯文本模型（deepseek-chat）：锁定两项视觉功能并返回明确提醒文案
    res_text = client.post("/api/system/api-probe", json={
        "api_provider": {"provider": "deepseek", "base_url": VIRTUAL_RELAY_ROOT + "/v1", "model": "deepseek-chat"},
        "api_key": temp_key,
        "verify_vision": False,
    })
    assert res_text.status_code == 200
    text_body = res_text.json()
    assert text_body["connected"] is True
    assert text_body["supports_vision"] is False
    assert text_body["locked_features"] == [
        "API 关键帧台桌与球员看图标定",
        "多拍画面三联图视觉技术精判",
    ]
    assert "当前模型仅支持纯文本" in text_body["vision_warning"]

    # 3) verify_vision=True：模型名字未知但传图被服务端拒绝时，自动切换为 supports_vision=False
    monkeypatch.setattr(requests, "get", lambda *a, **kw: _mock_http_response(200, {
        "data": [{"id": "relay-text-only-v1"}],
    }))
    monkeypatch.setattr(requests, "post", lambda *a, **kw: _mock_http_response(400, {
        "error": {"message": "This model only supports text input"},
    }))
    res_verify = client.post("/api/system/api-probe", json={
        "api_provider": {"provider": "sub2api", "base_url": VIRTUAL_RELAY_ROOT, "model": "relay-text-only-v1"},
        "api_key": temp_key,
        "verify_vision": True,
    })
    verify_body = res_verify.json()
    assert verify_body["connected"] is True
    assert verify_body["supports_vision"] is False
    assert verify_body["model_capabilities"]["relay-text-only-v1"]["vision"] is False
    assert len(verify_body["locked_features"]) == 2
    assert verify_body["vision_warning"]

    # 4) /models 返回 404 时自动回退轻量纯文本 ping
    monkeypatch.setattr(requests, "get", lambda *a, **kw: _mock_http_response(404, {"error": "not found"}))
    monkeypatch.setattr(requests, "post", lambda *a, **kw: _mock_http_response(200, {
        "choices": [{"message": {"content": "ok"}}],
    }))
    with api_key_scope(temp_key):
        fallback = probe_api_provider(ApiProviderConfig("sub2api", VIRTUAL_RELAY_ROOT, "gpt-6.2-sol"))
    assert fallback["connected"] is True
    assert fallback["models"] == ["gpt-6.2-sol"]


def test_cli_and_streamlit_sub2api_and_vision_lock(workspace, monkeypatch):
    """验证 CLI --api-provider sub2api 及 Streamlit 测活模型列表与纯文本锁定提醒。"""
    analyze = Mock(return_value=pipeline.AnalysisReport("input.mp4", 30, 60))
    monkeypatch.setattr(cli, "analyze_video", analyze)
    assert cli.main(["analyze", "input.mp4", "--api-provider", "sub2api", "--no-api-coach"]) == 0
    cfg = analyze.call_args.kwargs["compute_config"]
    assert cfg.api.provider == "sub2api"
    assert cfg.api.base_url == ""
    assert cfg.api.model == "gpt-6.2-sol"
    assert cfg.api.api_key_env == "SUB2API_API_KEY"

    with patch("tempfile.TemporaryDirectory", return_value=SimpleNamespace(name=str(workspace))):
        from streamlit.testing.v1 import AppTest

    script = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.chdir(workspace)
    monkeypatch.setattr(requests, "get", lambda *a, **kw: _mock_http_response(200, {
        "data": [{"id": "gpt-6.2-sol"}, {"id": "deepseek-chat"}],
    }))

    app = AppTest.from_file(str(script), default_timeout=20).run()

    def widget(items, title):
        return next(item for item in items if item.label == title)

    # 选择 DeepSeek 时立即弹出纯文本 warning 并禁用关键帧标定开关
    widget(app.selectbox, "API 提供商").select("DeepSeek").run()
    assert widget(app.checkbox, "API 关键帧标定球桌与球员").disabled is True
    assert widget(app.checkbox, "API 关键帧标定球桌与球员").value is False
    assert any("仅支持纯文本" in w.value for w in app.warning)

    # 选择 Sub2API (GPT)，默认 Base URL 为空，测试连接拉取模型列表并自动同步切换模型
    widget(app.selectbox, "API 提供商").select("Sub2API (GPT)").run()
    assert widget(app.text_input, "API Base URL").value == ""
    widget(app.text_input, "API Base URL").set_value(VIRTUAL_RELAY_ROOT).run()
    widget(app.text_input, "API Key").set_value("sk_" + uuid4().hex).run()
    widget(app.button, "测试连接并获取模型列表").click().run()
    assert not app.error and not app.exception
    model_picker = widget(app.selectbox, "选择已获取的模型")
    assert list(model_picker.options) == ["gpt-6.2-sol", "deepseek-chat"]
    model_picker.select("deepseek-chat").run()
    assert widget(app.text_input, "API Model").value == "deepseek-chat"
    assert widget(app.checkbox, "API 关键帧标定球桌与球员").disabled is True


def test_web_studio_core_pipeline_and_range_streaming(workspace):
    """验证 Web Studio 首页、GPU 遥测、零拷贝打开视频、HTTP Range 206 及异步 Demo 0%~100% 完整报告。"""
    sample_mp4 = video.make_synthetic_video(
        workspace / "sample_train.mp4",
        pipeline._demo_player(False),
        pipeline._demo_player(True),
    )
    app = create_app(workspace / "web_studio_out")
    client = TestClient(app)

    # 1) GET / 首页
    home = client.get("/")
    assert home.status_code == 200
    assert "text/html" in home.headers["content-type"]

    # 2) GET /api/system/gpu 硬件遥测
    gpu = client.get("/api/system/gpu")
    assert gpu.status_code == 200
    gpu_data = gpu.json()
    for key in ("cuda_available", "recommended_mode", "nvenc_available", "ffmpeg_available", "gpu"):
        assert key in gpu_data
    assert gpu_data["recommended_mode"] in ("cpu", "hybrid")

    # 3) POST /api/videos/open-local 本机零拷贝直开
    opened = client.post("/api/videos/open-local", json={"path": str(sample_mp4)})
    assert opened.status_code == 200
    meta = opened.json()
    vid = meta["video_id"]
    assert vid.startswith("v_")
    assert meta["filename"] == "sample_train.mp4"
    assert meta["frame_count"] == 90 and meta["width"] > 0 and meta["height"] > 0
    assert meta["stream_url"] == f"/api/videos/{vid}/stream"

    # 4) GET /api/videos/{vid}/stream Range 206 分段流 & 单帧 JPEG 抽取 & 预览标定
    stream = client.get(meta["stream_url"], headers={"Range": "bytes=0-63"})
    assert stream.status_code == 206
    assert stream.headers["Accept-Ranges"] == "bytes"
    assert stream.headers["Content-Range"].startswith("bytes 0-63/")
    assert stream.headers["Content-Length"] == "64"
    assert len(stream.content) == 64

    frame_res = client.get(f"/api/videos/{vid}/frame?frame=5")
    assert frame_res.status_code == 200
    assert frame_res.headers["content-type"] == "image/jpeg"
    assert len(frame_res.content) > 100

    preview_res = client.post(f"/api/videos/{vid}/preview", json={
        "frame_index": 15,
        "scene_id": 1,
        "use_api_calibration": False,
        "court_roi": [40.0, 120.0, 560.0, 340.0],
        "table": {"net_x": 320.0, "net_top_y": 210.0, "table_y": None},
        "compute_config": {"mode": "cpu", "max_players": 2},
    })
    assert preview_res.status_code == 200
    preview_body = preview_res.json()
    assert preview_body["frame_index"] == 15
    assert preview_body["preview_image_url"].startswith("/api/previews/p_")
    img_res = client.get(preview_body["preview_image_url"])
    assert img_res.status_code == 200 and img_res.headers["content-type"] == "image/jpeg"

    # 4b) POST /api/jobs/scan 扫描任务轮询
    scan_created = client.post("/api/jobs/scan", json={
        "video_id": vid,
        "clip_config": {"start_sec": 0.0, "end_sec": meta["duration_sec"], "skip_mode": "smart"},
    })
    assert scan_created.status_code == 200
    scan_jid = scan_created.json()["job_id"]
    scan_job = None
    scan_deadline = time.monotonic() + 25.0
    while time.monotonic() < scan_deadline:
        data = client.get(f"/api/jobs/{scan_jid}").json()
        if data["status"] in ("succeeded", "failed", "cancelled"):
            scan_job = data
            break
        time.sleep(0.05)
    assert scan_job is not None and scan_job["status"] == "succeeded"
    assert scan_job["progress"]["percent"] == 100.0
    assert scan_job["scan_result"] is not None and "rallies" in scan_job["scan_result"]

    # 5) POST /api/jobs/demo 异步任务轮询至 100% 并核对 players_view & urls
    created = client.post("/api/jobs/demo", json={"target_players": "all", "track_ball": True})
    assert created.status_code == 200
    job_id = created.json()["job_id"]

    final_job = None
    deadline = time.monotonic() + 45.0
    while time.monotonic() < deadline:
        polled = client.get(f"/api/jobs/{job_id}")
        assert polled.status_code == 200
        job_data = polled.json()
        assert 0.0 <= job_data["progress"]["percent"] <= 100.0
        if job_data["status"] in ("succeeded", "failed", "cancelled"):
            final_job = job_data
            break
        time.sleep(0.08)

    assert final_job is not None, "Demo 异步任务超时未结束"
    assert final_job["status"] == "succeeded", final_job.get("error")
    assert final_job["progress"]["percent"] == 100.0

    report = final_job["report"]
    assert report is not None
    assert set(report["urls"]) >= {"annotated_video", "html", "markdown", "json", "csv", "chart"}
    assert report["overview_lines"]
    players_view = report["players_view"]
    assert len(players_view) == 2
    first_player = players_view[0]
    assert first_player["player_id"] == 1
    assert len(first_player["strokes"]) == 3
    first_stroke = first_player["strokes"][0]
    assert first_stroke["orig_impact_sec"] is not None
    assert first_stroke["export_impact_sec"] is not None
    assert first_stroke["technique_source_label"]
    assert first_player["metric_rows"]
    assert first_player["technique_distribution"]

    # 验证标注视频 Range 206 流与双球员 CSV 下载均畅通无 404
    ann_res = client.get(report["urls"]["annotated_video"], headers={"Range": "bytes=0-31"})
    assert ann_res.status_code == 206 and len(ann_res.content) == 32
    for pv in players_view:
        csv_res = client.get(pv["csv_url"])
        assert csv_res.status_code == 200 and len(csv_res.content) > 20


def test_repository_privacy_guardrail_no_private_relay_domain():
    """扫描全仓源码、文档与测试，确保 0 命中任何私密中转站关键字。"""
    root = Path(__file__).resolve().parents[1]
    forbidden_token = ("jx" + "cz").lower()
    targets = [
        root / "app.py",
        root / "README.md",
        root / "mtt",
        root / "docs",
        root / "tests",
    ]
    text_suffixes = {".py", ".md", ".js", ".css", ".html", ".json", ".toml", ".txt"}
    offenders: list[str] = []

    for target in targets:
        files = [target] if target.is_file() else [
            p for p in target.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix.lower() in text_suffixes
        ]
        for file_path in files:
            content = file_path.read_text(encoding="utf-8", errors="ignore").lower()
            if forbidden_token in content:
                offenders.append(str(file_path.relative_to(root)))

    assert offenders == [], f"发现疑似私密域名残留文件: {offenders}"
