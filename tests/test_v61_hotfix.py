"""V6.1 性能与进度热修复回归。"""

import json
from pathlib import Path

import cv2
import numpy as np

from mtt import ApiProviderConfig, ComputeConfig, Stroke, api_key_scope
from mtt import api_calibration, api_stroke_classifier as classifier, pipeline, video
from mtt.ball import _MotionHistory


def test_read_frames_at_decodes_sorted_unique_indices(workspace):
    path = Path(workspace) / "frames.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 60))
    for index in range(20):
        writer.write(np.full((60, 80, 3), index, np.uint8))
    writer.release()
    frames = video.read_frames_at(path, [15, 2, 15])
    assert list(frames) == [2, 15]
    assert abs(int(frames[2][0, 0, 0]) - 0) <= 1
    assert abs(int(frames[15][0, 0, 0]) - 10) <= 1


def test_api_refinement_progress_and_context_key(monkeypatch):
    sequence = pipeline._demo_player(False)
    strokes = [Stroke(0, 15, 25, {"backswing": (5, 10), "follow_through": (20, 23)},
                      "forehand") for _ in range(10)]
    secret = "v61-temporary-key"
    provider = ApiProviderConfig("custom", "https://example.invalid/v1", "mock")
    config = ComputeConfig(api_provider=provider)
    seen = []

    monkeypatch.setattr(classifier, "read_frames_at", lambda *_: {
        index: np.zeros((480, 640, 3), np.uint8) for index in range(5, 24)
    })
    monkeypatch.setattr(classifier, "_triptych", lambda *args: "data:image/jpeg;base64,AA==")

    def complete(current_provider, messages):
        seen.append(current_provider.get_key())
        rows = json.loads(messages[-1]["content"][0]["text"]) ["strokes"]
        return json.dumps({"strokes": [
            {"id": row["id"], "technique": "forehand_loop", "confidence": .9,
             "evidence": "测试", "advice": "测试"} for row in rows
        ]})

    monkeypatch.setattr(api_calibration, "chat_completion", complete)
    updates = []
    with api_key_scope(secret):
        warnings = classifier.refine_strokes(
            "unused", {1: sequence}, {1: strokes}, config,
            progress_callback=updates.append)
    assert not warnings
    assert len(seen) == 2 and all(key == secret for key in seen)
    assert updates and all(a.percent <= b.percent for a, b in zip(updates, updates[1:]))
    assert updates[0].percent == 75.0 and updates[-1].percent == 83.5


def test_motion_history_downsamples_1080p_and_restores_mask_shape():
    first = np.zeros((1080, 1920, 3), np.uint8)
    second = first.copy()
    cv2.circle(second, (960, 540), 18, (255, 255, 255), -1)
    history = _MotionHistory()
    assert history.update(first) is None
    mask = history.update(second)
    assert history.scale == 640 / 1920
    assert mask.shape == first.shape[:2]
    assert mask.dtype == np.bool_
