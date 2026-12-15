"""验证实际编码、请求和多帧融合。HTTP 全部在进程内替换。"""

import base64
import json
from unittest.mock import Mock
from uuid import uuid4

import cv2
import numpy as np
import pytest
import requests

from mtt import ApiProviderConfig, ComputeConfig, FrameSpan, api_calibration as api, api_key_scope


@pytest.fixture
def endpoint(monkeypatch):
    post = Mock()
    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(api, "_candidate_frames", lambda *_: ((3, 6, 9), 6))
    monkeypatch.setattr(api, "read_frame_at", lambda *a, **kw: np.zeros((600, 1200, 3), np.uint8))
    with api_key_scope(uuid4().hex):
        yield post


def reading(index, dx=0):
    active = dict(slot=1, side="left", bbox=[.05+dx, .12, .26+dx, .89], handedness="left",
                  top_color="blue", bottom_color="black", is_active_player=True)
    return dict(frame_index=index, camera_view="side", confidence=.92, notes="",
                table_bbox=[.2+dx, .55, .8+dx, .66], net_line=[[.49, .49], [.51, .55]],
                players=[active, dict(active, slot=2, side="right", is_active_player=False)])


def calibrate(post, content):
    post.return_value.json.return_value = {"choices": [{"message": {"content": content}}]}
    return api.calibrate_scene("unused", FrameSpan(0, 12), ComputeConfig(), scene_id=7, anchor_frame=6)


def test_median_and_inactive_player(endpoint):
    rows = [reading(3), reading(6, .01), reading(9, .19)]
    result = calibrate(endpoint, json.dumps({"frames": rows}))
    assert not result.reason and result.court.source == "api_vision"
    assert result.court.table_bbox[0] == pytest.approx(.205 * 1200)
    assert result.court.ball_envelope and len(result.court.player_zones) == 2
    assert result.anchor.ids == [1] and result.anchor.handedness == {1: "left"}
    assert result.anchor.boxes[1][0] == pytest.approx(.055 * 1200)
    assert (result.anchor.frame_index, result.anchor.scene_id) == (6, 7)
    assert result.anchor.image.any() and result.anchor.clothing[1].locked
    endpoint.assert_called_once()
    args = endpoint.call_args
    assert args.args[0] == "https://api.openai.com/v1/chat/completions"
    assert args.kwargs["allow_redirects"] is False
    parts = args.kwargs["json"]["messages"][-1]["content"]
    images = [part["image_url"]["url"] for part in parts if part["type"] == "image_url"]
    assert len(images) == 3
    data = base64.b64decode(images[0].split(",")[1])
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert frame.shape == (512, 1024, 3) and frame.any()


def test_polygon_and_reversed_net(endpoint):
    rows = [reading(i) for i in (3, 6, 9)]
    for row in rows:
        del row["table_bbox"]
        row.update(table_polygon=[[.25, .54], [.75, .54], [.8, .68], [.2, .68]],
                   camera_view="oblique")
    rows[1]["net_line"].reverse()
    court = calibrate(endpoint, json.dumps({"frames": rows})).court
    assert court.camera_view == "oblique" and court.orientation in ("side", "end")
    assert len(court.table_polygon) == 4 and court.net_posts[0] != court.net_posts[1]


@pytest.mark.parametrize("invalid", [
    {"table_bbox": [.8, .5, .1, .6]}, {"table_bbox": [-.1, .5, .6, .7]},
    {"net_line": [[.5, .5], [.5, .5]]}, {"net_line": [[.1, .8], [.8, .9]]},
    {"confidence": float("nan")}, {"confidence": True}, {"camera_view": "bad"},
    {"players": [{}]}, {"players": [dict(reading(6)["players"][0], slot=3)]},
])
def test_invalid_geometry(endpoint, invalid):
    result = calibrate(endpoint, json.dumps({**reading(6), **invalid}))
    assert result.reason and result.court is result.anchor is None


@pytest.mark.parametrize("content", ["not json", "[]", '{"frames":[]}', '{"x":1,"x":2}'])
def test_malformed_response(endpoint, content):
    assert calibrate(endpoint, content).reason


@pytest.mark.parametrize("message", ["不支持 image_url", "This model only supports text"])
def test_rejected_vision(endpoint, message):
    endpoint.return_value.status_code = 400
    endpoint.return_value.json.return_value = {"error": {"message": message}}
    result = api.calibrate_scene("unused", FrameSpan(0, 12), ComputeConfig())
    assert result.vision_unsupported and result.reason and not result.court


def test_timeout_and_key_redaction(endpoint):
    secret = uuid4().hex
    with api_key_scope(secret):
        endpoint.side_effect = requests.Timeout(secret)
        result = api.calibrate_scene("unused", FrameSpan(0, 12), ComputeConfig())
    assert "超时" in result.reason and secret not in repr(result)


@pytest.mark.parametrize("url", ["http://example.invalid", "https://a:b@example.invalid", "https://a/?key=x"])
def test_invalid_endpoint(endpoint, url):
    with pytest.raises(api.ApiError):
        api.chat_completion(ApiProviderConfig(base_url=url), [])
    endpoint.assert_not_called()


def test_text_or_missing_key_does_not_send(endpoint, monkeypatch):
    text = ComputeConfig(api_provider=ApiProviderConfig("deepseek"))
    assert api.calibrate_scene("unused", FrameSpan(0, 12), text).vision_unsupported
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with api_key_scope(""):
        assert "Key" in api.calibrate_scene("unused", FrameSpan(0, 12), ComputeConfig()).reason
    endpoint.assert_not_called()
