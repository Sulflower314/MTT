"""本地姿态与追球接入、视觉精判和纯文本降级。"""

import base64
import json
from unittest.mock import Mock
from uuid import uuid4

import cv2
import numpy as np
import pytest
import requests

from mtt import (ApiProviderConfig, ComputeConfig, Stroke, TECHNIQUES, api_calibration,
                 api_key_scope, api_stroke_classifier as classifier, pipeline, pose, video)


def stroke():
    return Stroke(2, 15, 25, label="forehand", technique="forehand_drive",
                  technique_zh="正手攻球", technique_features={"elbow_angle_impact": 110.})


def reply(row):
    return dict(id=row["id"], technique="forehand_loop", confidence=.91, evidence="低位上挥",
                advice="先转腰，再收前臂")


def test_vision_batch_and_text_retry(monkeypatch):
    calls = []
    swings = [stroke() for _ in range(12)]
    monkeypatch.setattr(classifier, "read_frame_at",
                        lambda *a, **kw: np.zeros((480, 640, 3), np.uint8))

    def complete(provider, messages):
        data = messages[-1]["content"]
        calls.append(data)
        if isinstance(data, list):
            images = [x["image_url"]["url"] for x in data if x["type"] == "image_url"]
            assert len(images) == 5
            raw = np.frombuffer(base64.b64decode(images[0].split(",")[1]), np.uint8)
            h, w = cv2.imdecode(raw, cv2.IMREAD_COLOR).shape[:2]
            assert w == 3 * h
            raise api_calibration.VisionUnsupported("不支持图片")
        rows = json.loads(data)["strokes"]
        assert all("image_frames" not in row and row["features"]["elbow_angle_impact"] == 110
                   for row in rows)
        return json.dumps({"strokes": [reply(row) for row in rows]})

    monkeypatch.setattr(api_calibration, "chat_completion", complete)
    with api_key_scope(uuid4().hex):
        warnings = classifier.refine_strokes("unused", {1: pipeline._demo_player(False)},
                                             {1: swings}, ComputeConfig())
    assert len(calls) == 3 and warnings
    assert all(s.technique_source == "api_text" and s.technique_zh == "正手拉弧圈" for s in swings)


@pytest.mark.parametrize("change", [{"confidence": 1.1}, {"confidence": True}, {"technique": "bad"},
                                    {"technique": "backhand_loop"}, {"id": 44}, {"advice": ""}])
def test_partial_validation(change):
    first, second = stroke(), stroke()
    rows = [{**reply({"id": 1}), **change}, reply({"id": 2})]
    assert classifier._apply_response(json.dumps(rows), [(1, 1, first), (2, 2, second)], {2: None}) == 1
    assert first == stroke()
    assert second.technique_source == "api_vision" and second.label == "forehand"


def test_deepseek_pipeline_with_coach(workspace, monkeypatch):
    class Player:
        def __init__(self):
            self.frames = iter(pipeline._demo_player(False).frames)

        def estimate(self, image, timestamp_ms):
            return next(self.frames)

        def close(self):
            pass

    source = video.make_synthetic_video(workspace / "pair.mp4", pipeline._demo_player(False),
                                        pipeline._demo_player(True))
    monkeypatch.setitem(pose._BACKENDS, "local-test", Player)
    provider = ApiProviderConfig("deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", uuid4().hex)
    calls = []

    def post(url, **kwargs):
        assert url == "https://api.deepseek.com/v1/chat/completions"
        body = kwargs["json"]
        assert body["model"] == "deepseek-chat"
        content = body["messages"][-1]["content"]
        assert isinstance(content, str) and "image_url" not in content and str(source) not in content
        data = json.loads(content)
        calls.append(data)
        if "techniques" in data:
            assert all("elbow_angle_impact" in row["features"] for row in data["strokes"])
            result = json.dumps({"strokes": [dict(reply(row), technique="block") for row in data["strokes"]]})
        else:
            result = "训练建议"
        response = Mock(status_code=200)
        response.json.return_value = {"choices": [{"message": {"content": result}}]}
        return response

    monkeypatch.setattr(requests, "post", post)
    cfg = ComputeConfig(mode="api", api_provider=provider, enable_api_calibration=True,
                        enable_api_stroke_refiner=True)
    report = pipeline.analyze_video(source, workspace, backend="local-test", compute_config=cfg)
    assert len(calls) == 2 and report.court.source != "api_vision"
    assert report.strokes and all(s.technique_source == "api_text" for s in report.strokes)
    assert report.players[0].coach == "训练建议" and report.warnings
    assert calls[1]["strokes"][0]["technique"] == "block"


@pytest.mark.parametrize("response", ["[]", "nonsense", '{"strokes": null}'])
def test_malformed_text_retains_local_result(response, monkeypatch):
    monkeypatch.setattr(api_calibration, "chat_completion", Mock(return_value=response))
    swings = [stroke()]
    with api_key_scope(uuid4().hex):
        config = ComputeConfig(api_provider=ApiProviderConfig("deepseek"))
        assert classifier.refine_strokes("no-video", {}, {1: swings}, config)
    assert swings == [stroke()]


def test_all_labels_round_trip():
    codes = [code for code in TECHNIQUES if code not in ("unknown", "other")]
    batch = [(i, 1, Stroke(0, 1, 2)) for i in range(len(codes))]
    rows = [dict(reply({"id": i}), technique=code) for i, code in enumerate(codes)]
    assert classifier._apply_response(json.dumps(rows), batch, {}) == 15
    assert [s.technique_zh for _, _, s in batch] == [TECHNIQUES[c] for c in codes]
