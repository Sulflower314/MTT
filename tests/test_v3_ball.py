from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from mtt import ball
from mtt.models import ComputeConfig, CourtGeometry, Landmark, PoseFrame, PoseSequence
from mtt.segmentation import refine_impacts, segment_strokes
from mtt.video import make_synthetic_video


TABLE = ball.TableConfig(320, 264, 287, 400)


def _video(monkeypatch, images):
    monkeypatch.setattr(ball, "read_video", lambda _: ((i, i/30, im) for i, im in enumerate(images)))


def _frames(count):
    return [np.full((480, 640, 3), 23*(i % 3), np.uint8) for i in range(count)]


def test_auto_local_only_and_yolo_options(monkeypatch, workspace):
    weights = workspace / "tt_ball_yolo.pt"
    weights.touch()
    monkeypatch.setattr(ball, "DEFAULT_BALL_MODEL", weights)
    model = Mock(names={0: "ball"})
    model.names = {0: "ball"}
    model.predictor = SimpleNamespace(model=SimpleNamespace(fp16=True))
    model.predict.return_value = [SimpleNamespace(boxes=None)]
    load = Mock(return_value=model)
    monkeypatch.setattr(ball, "load_yolo", load)
    info = {"gpu_status": {"cuda": True}}
    config = ComputeConfig(mode="hybrid", ball_imgsz=960, ball_conf=.22)
    detector = ball.create_detector(config, info)
    assert detector.detect(_frames(1)[0]) == []
    load.assert_called_once_with(weights, "detect")
    assert model.predict.call_args.kwargs == {
        "device": 0, "verbose": False, "half": True, "classes": [0], "imgsz": 960, "conf": .22,
    }
    assert info["ball_backend"] == "yolo_ball_gpu" and info["ball_device"] == "gpu"
    assert isinstance(ball.create_detector(ComputeConfig(), {}), ball.MotionDetector)
    with pytest.raises(RuntimeError, match="ball_weights"):
        ball.create_detector(ComputeConfig(mode="gpu", ball_backend="yolo_ball_gpu"), info)
    with pytest.raises(RuntimeError, match="CUDA"):
        ball.create_detector(config, {"gpu_status": {"cuda": False}})


class _Detector:
    def __init__(self, points):
        self.points = iter(points)
        self.batches = []
        self.closed = False

    def detect_batch(self, images):
        self.batches.append(len(images))
        return [next(self.points) for _ in images]

    def close(self):
        self.closed = True


def test_predicted_roi_recovers_main_observation(monkeypatch):
    points = [[(x, 190)] for x in (100, 120, 140)] + [[], [(180, 190)], [(200, 190)]]
    detector = _Detector(points)
    detector.detect_roi = Mock(return_value=[(160, 190), (410, 190)])
    _video(monkeypatch, _frames(len(points)))
    info = {}
    track = ball.track_ball("fake", PoseSequence([]), TABLE, detector,
                           config=ComputeConfig(batch_size=4), info=info)
    assert detector.batches == [4, 2] and not detector.closed
    image, prediction = detector.detect_roi.call_args.args
    assert image.shape[:2] == (480, 640) and prediction == pytest.approx((160, 190), abs=2)
    assert [p.x for p in track.points] == [100, 120, 140, 160, 180, 200]
    assert info["ball_diagnostics"]["roi_recovered"] == 1
    assert info["ball_diagnostics"]["detection_rate"] == 1


def test_yolo_crops_384_and_restores_pixels(monkeypatch):
    detector = object.__new__(ball.YoloBallDetector)
    detector.detect = Mock(return_value=[(20, 40)])
    assert detector.detect_roi(_frames(1)[0], (630, 460)) == [(266, 116)]
    assert detector.detect.call_args.args[0].shape == (768, 768, 3)


def test_three_frame_motion_rejects_flicker():
    detector = ball.MotionDetector()
    first = _frames(1)[0]
    cv2.circle(first, (30, 50), 4, (255, 255, 255), -1)
    second = np.zeros_like(first)
    cv2.circle(second, (90, 90), 4, (0, 155, 255), -1)
    third = first.copy()
    cv2.circle(third, (170, 130), 4, (255, 255, 255), -1)
    assert detector.detect(first) == []
    assert detector.detect(second) == [(90, 90)]
    assert detector.detect(third) == [(170, 130)]


def test_gpu_supplements_pan_and_duplicate_frames(monkeypatch):
    base = np.full((480, 640, 3), 38, np.uint8)
    for y in range(35, 465, 63):
        for x in range(27, 620, 71):
            cv2.rectangle(base, (x, y), (x+12, y+10), (125, 140, 115), -1)
    cv2.circle(base, (105, 74), 5, (45, 65, 230), -1)
    cv2.circle(base, (305, 104), 5, (240, 240, 240), -1)
    images, detections, expected = [], [], {}
    for n in range(8):
        shift = 4*n
        image = cv2.warpAffine(base, np.float32([[1, 0, shift], [0, 1, 0]]), (640, 480))
        x, y = 88+65*n, 195 + (n-3)**2
        cv2.ellipse(image, (x, y), (36, 8), 0, 0, 360, (232, 232, 232), -1)
        if 0 < n < 7:
            expected[len(images)] = (x, y)
        images.append(image)
        detections.append([(105+shift, 74), (305+shift, 104)])
        if n in (2, 3):
            images.append(image.copy())
    _video(monkeypatch, images)
    detector = _Detector(detections)
    detector.device = "gpu"
    track = ball.track_ball("fake", PoseSequence([]), TABLE, detector,
                           config=ComputeConfig(batch_size=3))
    measured = {p.frame_index: (p.x, p.y) for p in track.points if not p.predicted}
    assert measured.keys() == expected.keys()
    for index, point in measured.items():
        assert point == pytest.approx(expected[index], abs=6)
    assert [p.frame_index for p in track.points if p.predicted] == [3, 5]
    assert detector.batches == [3, 3, 2]
    assert track.diagnostics.total_frames == 10
    assert track.diagnostics.detected_frames == 6 and track.diagnostics.static_rejected >= 12
    assert [event["frame"] for event in track.crossings] == [5]


def test_rallies_survive_long_gap_and_only_short_gap_is_interpolated(monkeypatch):
    values = [[(100+20*i, 150+i*i)] if i != 3 else [(175, 230)] for i in range(8)]
    values += [[] for _ in range(8)]
    values += [[(500-20*i, 160+i*i)] if not 1 <= i <= 4 else [] for i in range(8)]
    _video(monkeypatch, _frames(len(values)))
    track = ball.track_ball("fake", PoseSequence([]), TABLE, _Detector(values))
    assert [p.frame_index for p in track.points] == [*range(8), *range(16, 24)]
    by_frame = {p.frame_index: p for p in track.points}
    assert by_frame[3].predicted and by_frame[3].y == pytest.approx(159, abs=2)
    assert all(by_frame[i].predicted for i in range(17, 21))
    assert not track.crossings and not track.turns
    assert track.diagnostics.detected_frames == 11


def test_repeated_same_side_reversals_lose_to_crossing(monkeypatch):
    # 同一半台交替出现的高排名假点不应抢走连续过网的低排名观测。
    values = [[(510 if i % 2 else 555, 185), (115 + i*30, 165 + (i-6)**2)]
              for i in range(13)]
    _video(monkeypatch, _frames(len(values)))
    track = ball.track_ball("fake", PoseSequence([]), TABLE, _Detector(values))
    assert [p.x for p in track.points] == [115 + i*30 for i in range(13)]
    assert len(track.crossings) == 1


def _player(x, wrist_x=None):
    points = [Landmark(0, 0, visibility=0) for _ in range(33)]
    for i, (u, v) in {
        11: (x-20, 150), 12: (x+20, 150), 16: (wrist_x or x+18, 170), 14: (x-4, 170),
        23: (x-10, 234), 24: (x+10, 234), 25: (x-9, 300), 27: (x-13, 360),
    }.items():
        points[i] = Landmark(u/640, v/480)
    return PoseSequence([PoseFrame(0, 0, points)])


def test_court_corridor_body_and_wrist(monkeypatch):
    values = [[(100, 205), (90, 300), (118, 170), (10, 162), (620, 95)],
              [(135, 170)], [(152, 170)]]
    _video(monkeypatch, _frames(len(values)))
    court = CourtGeometry(640, 480, table_bbox=(95, 275, 510, 320),
                          ball_envelope=(0, 125, 610, 390), confidence=.9)
    players = {2: _player(100), 7: _player(500)}
    track = ball.track_ball("fake", players[2], TABLE, _Detector(values),
                           court=court, players=players)
    assert [p.x for p in track.points] == [118, 135, 152]
    assert track.diagnostics.body_rejected == 2
    assert track.diagnostics.envelope_rejected == 1
    assert track.diagnostics.action_rejected == 1


def test_wrist_relative_to_shoulder_drives_action_window_and_sector(monkeypatch):
    count = 80
    _video(monkeypatch, _frames(count))
    players = {}
    for player_id, x in ((1, 100), (2, 500)):
        sequence = PoseSequence([])
        for index in range(count):
            shift = 3*min(index, 10)
            pose = _player(x+shift, x+shift+(18 if index < 40 else 50)).frames[0]
            pose.frame_index = index
            sequence.frames.append(pose)
        players[player_id] = sequence
    values = [[] for _ in range(count)]
    values[8] = [(260, 171)]
    values[9] = [(265, 171)]
    values[39] = [(153, 170)]
    values[40] = [(195, 170)]
    values[41] = [(216, 170)]
    values[42] = [(237, 170)]
    court = CourtGeometry(640, 480, confidence=.9)
    track = ball.track_ball("fake", players[1], TABLE, _Detector(values),
                           court=court, players=players)
    assert track.diagnostics.action_rejected == 2
    assert [p.frame_index for p in track.points] == list(range(39, 43))


def test_cropped_table_allows_single_player_ball_to_reach_right_edge(monkeypatch):
    _video(monkeypatch, _frames(3))
    values = [[(574, 193)], [(605, 190)], [(635, 194)]]
    court = CourtGeometry(640, 480, table_bbox=(100, 270, 639, 321),
                          ball_envelope=(35, 150, 580, 345), confidence=.9)
    track = ball.track_ball("fake", _player(100), TABLE, _Detector(values), court=court)
    assert [p.x for p in track.points] == [574, 605, 635]
    assert track.diagnostics.action_rejected == 0
    assert track.diagnostics.envelope_rejected == 0


def test_demo_keeps_crossings_bounces_and_wrist_contacts(workspace):
    from mtt.pipeline import _demo_player

    left, right = _demo_player(False), _demo_player(True)
    video = make_synthetic_video(workspace / "demo.mp4", left, right)
    track = ball.track_ball(video, left, TABLE)
    players = {1: left, 2: right}
    refine_impacts(players, {i: segment_strokes(seq) for i, seq in players.items()}, track)
    assert len(track.crossings) == 6
    assert track.bounces == [10, 25, 40, 55, 70, 85]
    assert track.contacts == {15: 1, 30: 2, 45: 1, 60: 2, 75: 1}
    assert 5 < track.speed_m_s < 6
