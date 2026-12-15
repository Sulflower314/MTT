"""在同一原片上核对切点、扫描和标注视频的帧号。"""

import json
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from mtt import pose
from mtt.models import ClipConfig
from mtt.pipeline import _demo_player, analyze_video
from mtt.video import _writer, make_synthetic_video, probe_video, read_video


def _camera(frame, reverse):
    image = frame.copy()
    wall = (104, 143, 189) if reverse else (190, 184, 174)
    image[cv2.inRange(image, (40, 27, 10), (90, 66, 52)) > 0] = wall
    image[390:] = (68, 77, 130) if reverse else (112, 95, 83)
    cv2.rectangle(image, (148, 286), (492, 333), (70, 124, 36), -1)
    cv2.rectangle(image, (148, 286), (492, 333), (237, 240, 238), 2)
    cv2.line(image, (320, 315), (320, 258), (237, 240, 238), 3)
    if reverse:
        transform = np.float32([[.80, 0, 92], [0, .80, 10]])
        image = cv2.warpAffine(cv2.flip(image, 1), transform, (640, 480), borderValue=wall)
    return image


def _multi_camera_video(workspace):
    source = make_synthetic_video(workspace / "pair.mp4", _demo_player(False), _demo_player(True))
    target = workspace / "gym.mp4"
    with _writer(target, 30, 640, 480) as writer:
        for _ in range(60):
            writer.write(np.zeros((480, 640, 3), np.uint8))
        for _, _, image in read_video(source):
            still = _camera(image, False)
            writer.write(still)
        for _ in range(180):
            writer.write(still)
        for _, _, image in read_video(source):
            writer.write(_camera(image, True))
    return target


def test_scan_to_export_on_real_video(workspace, monkeypatch):
    from mtt.rally import scan_video_segments

    class NoPose:
        def estimate(self, image, timestamp_ms):
            return None

        def close(self):
            pass

    monkeypatch.setitem(pose._BACKENDS, "no-pose", NoPose)
    path = _multi_camera_video(workspace)
    config = ClipConfig(skip_mode="smart")
    scan = scan_video_segments(path, clip_config=config)
    assert [s.start_frame for s in scan.scenes] == [0, 60, 330]
    assert 60 <= scan.recommended_preview_frame < 150
    selected = [r for r in scan.rallies if r.selected]
    assert len(selected) == 2
    first, second = selected
    assert first.start_frame == 60 and 149 <= first.end_frame < 210
    assert second.start_frame == 330 and second.end_frame == 420
    expected = first.end_frame - 60 + 90
    with patch("mtt.rally.scan_video_segments", side_effect=AssertionError("重复扫描")):
        report = analyze_video(path, workspace, backend="no-pose", clip_config=config, scan_result=scan)
    assert report.frame_count == expected == probe_video(workspace / "annotated.mp4").frame_count
    data = json.loads((workspace / "report.json").read_text(encoding="utf8"))
    a, b = [s["court"] for s in data["scenes"] if s["has_table"]]
    assert a["source"] == b["source"] == "auto"
    assert abs(a["table_y"] - b["table_y"]) > 30
    rows = [r for r in data["rallies"] if r["selected"]]
    assert rows[0]["export_start_sec"] == 0
    assert rows[1]["export_start_sec"] == pytest.approx((first.end_frame - 60) / 30)
    assert rows[1]["start_sec"] == 11
    assert all(any(r.start_frame <= p.frame_index < r.end_frame for r in selected)
               for p in report.ball.points)
    assert report.ball.diagnostics.total_frames == expected
    assert report.clip_summary["skipped_idle_sec"] == pytest.approx((330 - first.end_frame) / 30)


def test_off_preserves_cuts_and_all_frames(workspace):
    from mtt.pipeline import _clip_plan, _scan
    path = _multi_camera_video(workspace)
    video = probe_video(path)
    config = ClipConfig()
    bounds = config.frame_span(video)
    scan = _scan(path, video, config, bounds, None)
    _, _, _, timeline = _clip_plan(scan, config, bounds)
    assert timeline.frame_count == video.frame_count
    assert [s.start_frame for s in timeline.spans] == [0, 60, 330]
