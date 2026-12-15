"""V5 公共接口、会话隔离与跨模块回归。"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from threading import Barrier
from uuid import uuid4

import pytest
import requests

from mtt import (ApiProviderConfig, ClipConfig, ComputeConfig, RallySegment, SceneSegment,
                 Stroke, TECHNIQUES, VideoScanResult, api_key_scope, pipeline, pose, video)


def test_v4_config_and_stroke_compatibility():
    config = ComputeConfig(api_base_url="https://example.invalid/v1", api_model="legacy",
                           api_key_env="MTT_TEST_ENV")
    assert config.api.base_url == config.api_base_url
    assert config.api.model == config.api_model
    assert config.api.api_key_env == config.api_key_env
    assert replace(config, api_model="new").api.model == "new"
    assert not config.enable_api_calibration and not config.enable_api_stroke_refiner
    provider = ApiProviderConfig("deepseek")
    assert replace(config, api_provider=provider).api is provider
    assert not provider.supports_vision
    assert replace(provider, vision_capable=True).supports_vision
    assert not replace(config.api, vision_capable=False).supports_vision
    assert len(set(TECHNIQUES) - {"other", "unknown"}) == 15
    stroke = Stroke(1, 2, 3, {}, "forehand")
    assert stroke.label == "forehand" and stroke.raw_impact_frame == 2
    assert stroke.technique_zh == TECHNIQUES[stroke.technique]


def test_password_scope_isolated_even_on_error(monkeypatch):
    config = ComputeConfig(api_provider=ApiProviderConfig(api_key_env="MTT_TEST_ENV"))
    default = uuid4().hex
    monkeypatch.setenv(config.api.api_key_env, default)
    barrier = Barrier(2, timeout=10)

    def session(secret):
        with pytest.raises(RuntimeError, match="中止"):
            with api_key_scope(secret):
                barrier.wait()
                assert config.api.get_key() == secret
                assert os.environ[config.api.api_key_env] == default
                assert secret not in repr(asdict(config))
                raise RuntimeError("中止")
        return config.api.get_key()

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(session, [uuid4().hex, uuid4().hex])) == [default, default]


@pytest.mark.parametrize("vision", [False, True])
def test_two_scenes_with_skipped_rally(workspace, monkeypatch, vision):
    """跨机位检查原始时间轴，并保证视觉遭拒后不再发图。"""
    source = video.make_synthetic_video(workspace / "match.mp4", pipeline._demo_player(False),
                                        pipeline._demo_player(True))
    scan = VideoScanResult(video.probe_video(source), [
        SceneSegment(1, 0, 60, 0, 2, representative_frame=15, is_primary=True),
        SceneSegment(2, 60, 90, 2, 3, representative_frame=75),
    ], [
        RallySegment(1, 1, 0, 30, 0, 1),
        RallySegment(2, 1, 30, 60, 1, 2, status="idle", selected=False),
        RallySegment(3, 2, 60, 90, 2, 3),
    ])

    class Pair:
        def __init__(self):
            self.frames = zip(pipeline._demo_player(False).frames, pipeline._demo_player(True).frames)

        def estimate(self, image, timestamp_ms):
            return list(next(self.frames))

        def close(self):
            pass

    monkeypatch.setitem(pose._BACKENDS, "v5-pair", Pair)
    key = uuid4().hex
    image_calls, features, sent_frames = [], [], []

    def post(url, **kwargs):
        assert kwargs["headers"]["Authorization"] == "Bearer " + key
        assert not kwargs["allow_redirects"]
        content = kwargs["json"]["messages"][-1]["content"]
        response = requests.Response()
        if isinstance(content, list):
            image_calls.append(url)
            if not vision:
                response.status_code = 400
                response._content = b'{"error":{"message":"image_url is not supported by this model"}}'
                return response
            labels = [part["text"] for part in content if part["type"] == "text"]
            if labels[0].startswith("frame_index"):
                indices = [int(label.split()[1]) for label in labels]
                sent_frames.append(indices)
                players = [dict(slot=i, side=side, bbox=[x-.11, .15, x+.11, .92],
                                handedness="right", is_active_player=True,
                                top_color="unknown", bottom_color="unknown")
                           for i, side, x in [(1, "left", .18), (2, "right", .82)]]
                frames = [dict(frame_index=index, table_bbox=[.19, .59, .81, .64],
                               net_line=[[.49, .54], [.51, .56]], camera_view="side",
                               players=players, confidence=.96, notes="") for index in indices]
                response.status_code = 200
                response._content = json.dumps({"choices": [{"message": {
                    "content": json.dumps({"frames": frames})}}]}).encode()
                return response
            content = labels[0]
        assert "image_url" not in content and str(workspace) not in content
        payload = json.loads(content)
        reply = "练习还原步。" + key
        if "techniques" in payload:
            features.extend(payload["strokes"])
            reply = json.dumps({"strokes": [
                dict(id=row["id"], technique="block", confidence=.81, evidence="短引拍" + key,
                     advice="重心迎前") for row in payload["strokes"]]})
        response.status_code = 200
        response._content = json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
        return response

    monkeypatch.setattr(requests, "post", post)
    observed = []
    original_track = pipeline.detect_ball

    def track(*args, **kwargs):
        observed.append(kwargs["court"].source)
        return original_track(*args, **kwargs)

    monkeypatch.setattr(pipeline, "detect_ball", track)
    config = ComputeConfig(mode="api", enable_api_calibration=True, enable_api_stroke_refiner=True,
                           api_provider=ApiProviderConfig("custom", "https://example.invalid/v1", "mock"))
    with api_key_scope(key):
        report = pipeline.analyze_video(source, workspace, backend="v5-pair", compute_config=config,
                                        scan_result=scan, clip_config=ClipConfig(skip_mode="smart"))
    if vision:
        assert len(sent_frames) == 2
        assert all(2 <= len(group) <= 3 for group in sent_frames)
        assert max(sent_frames[0]) < 30 and min(sent_frames[1]) >= 60
        assert len(image_calls) == 3
    else:
        assert len(image_calls) == 1
    assert report.frame_count == 60
    assert len(observed) == 2 and all((source == "api_vision") == vision for source in observed)
    assert all((scene.court.source == "api_vision") == vision for scene in report.scenes)
    assert {(row["scene_id"], row["rally_id"]) for row in features} == {(1, 1), (2, 3)}
    assert all(row["impact_frame"] < 30 or row["impact_frame"] >= 60 for row in features)
    expected = "api_vision" if vision else "api_text"
    assert all(s.technique_source == expected for p in report.players for s in p.strokes)
    assert all("还原步" in p.coach for p in report.players if p.strokes)
    for path in workspace.iterdir():
        if path.suffix in {".json", ".md", ".html", ".csv"}:
            assert key not in path.read_text(encoding="utf-8")
