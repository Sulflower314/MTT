from dataclasses import replace
from math import tanh
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from mtt import pose, tracker
from mtt.models import (ComputeConfig, CourtGeometry, LANDMARK_INDEX, Landmark,
                        PoseFrame, PoseSequence)
from mtt.pipeline import _demo_player, _synthetic_sequence
from mtt.segmentation import SegmentationConfig, segment_strokes
from mtt.smoothing import smooth_sequence


def _frame(index, points, width=160, height=80):
    landmarks = [Landmark(0, 0, visibility=0) for _ in range(33)]
    for name, coordinates in points.items():
        landmarks[LANDMARK_INDEX[name]] = Landmark(*coordinates)
    return PoseFrame(index, index / 30, landmarks, width, height)


def test_one_euro_reduces_jitter_and_follows_fast_motion():
    x = [.5 + (-1)**i * .012 for i in range(30)] + [.8] * 6
    seq = PoseSequence([_frame(i, {"right_wrist": (value, .6, .1)})
                        for i, value in enumerate(x)], 30, 160, 80)
    smoothed = smooth_sequence(seq)
    fixed = smooth_sequence(seq, beta=0)
    wrist_x = [f.point("right_wrist").x for f in smoothed.frames]
    assert np.std(wrist_x[10:30]) < np.std(x[10:30]) / 2
    assert fixed.frames[30].point("right_wrist").x < wrist_x[30] < .8
    assert [f.point("right_wrist").x for f in seq.frames] == x
    assert smoothed.frames[17].timestamp == seq.frames[17].timestamp
    assert (smoothed.fps, smoothed.width, smoothed.height) == (30, 160, 80)


@pytest.mark.parametrize("missing", ["visibility", "empty", "invalid", "index", "time"])
def test_one_euro_resets_across_missing_data(missing):
    first = _frame(0, {"right_wrist": (.2, .1, 0, .8)})
    middle = _frame(1, {"right_wrist": (.3, .1, 0, .3)})
    last = _frame(2, {"right_wrist": (.8, .7, .2, .9)})
    if missing == "empty":
        middle.landmarks = []
    elif missing == "invalid":
        middle = _frame(1, {"right_wrist": (float("nan"), .1)})
    elif missing == "time":
        last = replace(last, frame_index=1, timestamp=1.0)
    source = [first, last] if missing in {"index", "time"} else [first, middle, last]
    smoothed = smooth_sequence(PoseSequence(source)).frames
    assert smoothed[-1] == last
    if len(smoothed) == 3:
        assert smoothed[1].point("right_wrist") is None
    if missing == "empty":
        assert smoothed[1].landmarks == []


@pytest.mark.parametrize("status,expected", [("present", ["l"]), ("absent", ["m"]),
                                             ("invalid", ["l", "m"])])
def test_yolo_chooses_local_weights(workspace, monkeypatch, status, expected):
    heavy, medium = workspace / "l.pt", workspace / "m.pt"
    if status != "absent":
        heavy.touch()
    medium.touch()
    monkeypatch.setattr(pose, "PREFERRED_GPU_MODEL", heavy)
    monkeypatch.setattr(pose, "DEFAULT_GPU_MODEL", medium)
    loaded = []

    def load(path, task):
        assert task == "pose"
        loaded.append(path.stem)
        if path == heavy and status == "invalid":
            raise RuntimeError("invalid checkpoint")
        return object()

    monkeypatch.setattr(pose, "load_yolo", load)
    pose.YoloPoseGPU().close()
    assert loaded == expected
    loaded.clear()
    pose.YoloPoseGPU(medium).close()
    assert loaded == ["m"]
    with pytest.raises(RuntimeError, match="gpu_weights"):
        pose.YoloPoseGPU(workspace / "missing.pt")
    assert loaded == ["m"]


def test_yolo_legacy_and_configured_predict_options(workspace, monkeypatch):
    weights = workspace / "pose.pt"
    weights.touch()
    image = np.zeros((80, 160, 3), np.uint8)
    rows = np.tile([40., 60., .9], (1, 17, 1))
    result = SimpleNamespace(keypoints=SimpleNamespace(
        data=SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: rows))))
    predict = Mock(return_value=[result])
    monkeypatch.setattr(pose, "load_yolo", lambda *args: SimpleNamespace(predict=predict))
    with_legacy = pose.YoloPoseGPU(weights)
    frame = with_legacy.estimate(image, 0)[0]
    with_legacy.close()
    assert predict.call_args.kwargs == {"device": 0, "half": True, "max_det": 4, "verbose": False}
    assert (frame.point("right_wrist").x, frame.point("right_wrist").y) == (.25, .75)
    assert len(frame.landmarks) == 33 and frame.point("right_index") is None

    cfg = ComputeConfig(mode="gpu", gpu_weights=str(weights), use_fp16=False,
                        pose_imgsz=800, pose_conf=.6)
    estimator = pose._estimator(cfg.gpu_backend, True, cfg,
                                {"gpu_status": {"cuda": True, "ultralytics": True}}, {})
    estimator.estimate(image, 0)
    estimator.close()
    assert predict.call_args.kwargs == {"device": 0, "half": False, "max_det": 4,
                                        "verbose": False, "imgsz": 800, "conf": .6}


@pytest.mark.parametrize("with_court", [False, True])
def test_schedule_forwards_court_only_when_supplied_and_retains_joint_detection(monkeypatch, with_court):
    image = np.zeros((80, 160, 3), np.uint8)
    monkeypatch.setattr(pose, "read_video", lambda _: (row for row in [(0, 0., image)]))
    monkeypatch.setattr(pose, "video_fps", lambda _: 30)
    estimator = Mock(spec=["estimate", "close"])
    estimator.estimate.return_value = _frame(0, {"right_wrist": (.5, .5)})
    monkeypatch.setitem(pose._BACKENDS, "v3-test", lambda: estimator)
    track = Mock()
    track.update.return_value = {2: estimator.estimate.return_value}
    get_tracker = Mock(return_value=track)
    monkeypatch.setattr(tracker, "PlayerTracker", get_tracker)
    sequences = {2: PoseSequence([estimator.estimate.return_value])}

    def select(history, fps, width, height, **options):
        assert history[0].keys() == {2}
        if options:
            options["info"]["locked_players"] = [2]
        return sequences

    stable = Mock(side_effect=select)
    monkeypatch.setattr(tracker, "stable_sequences", stable)
    detector = Mock(spec=["detect", "close"])
    detector.detect.return_value = []

    def create(config, info, factory):
        info.update(ball_device="cpu", ball_backend="test")
        return detector

    monkeypatch.setattr(pose, "create_detector", create)
    table = object()
    ball_tracker = Mock()
    create_ball_tracker = Mock(return_value=ball_tracker)
    monkeypatch.setattr(pose, "BallTracker", create_ball_tracker)
    info = {}
    court = CourtGeometry(160, 80) if with_court else None
    cfg = ComputeConfig(use_pipeline=False, max_players=1, preview_ids=(2,))
    hook = object()
    result, ball = pose.scheduled_analysis("clip", cfg, "v3-test", info, court=court,
                                           enable_reid=True, face_hook=hook, track_ball=True, table=table)
    assert result is sequences and ball is ball_tracker.finish.return_value
    assert stable.call_args.args[1:] == (30, 160, 80)
    if with_court:
        get_tracker.assert_called_once_with(30, True, hook, court=court)
        assert stable.call_args.kwargs == {"court": court, "max_players": 1, "preview_ids": (2,), "info": info}
        assert info["locked_players"] == [2]
    else:
        get_tracker.assert_called_once_with(30, True, hook)
        assert stable.call_args.kwargs == {}
    create_ball_tracker.assert_called_once_with(30, table)
    ball_tracker.update.assert_called_once_with(0, image, [])
    detector.close.assert_called_once()
    estimator.close.assert_called_once()


def test_refine_maps_padded_crops_and_keeps_gaps_and_another_player(monkeypatch):
    original = _frame(0, {"left_shoulder": (.125, .25), "right_shoulder": (.375, .25),
                          "left_hip": (.125, .75), "right_hip": (.375, .75),
                          "right_wrist": (.375, .5)})
    right = _frame(0, {"left_shoulder": (.75, .25), "right_shoulder": (1, .25),
                       "left_hip": (.75, .75), "right_hip": (1, .75)})
    gap = PoseFrame(1, 1 / 30, [], 160, 80)
    sequences = {2: PoseSequence([original, gap], 30, 160, 80),
                 5: PoseSequence([right, gap], 30, 160, 80)}
    image = np.zeros((80, 160, 3), np.uint8)
    image[:, :, 0] = np.arange(160)
    monkeypatch.setattr(pose, "read_video", lambda _: (row for row in [(0, 0., image), (1, 1/30, image)]))
    refined = _frame(0, {"left_shoulder": (1/6, 1/6), "right_shoulder": (5/6, 1/6),
                         "left_hip": (1/6, 5/6), "right_hip": (5/6, 5/6),
                         "right_index": (.5, .6, .2, .8)})
    wrong_player = _frame(0, {"left_shoulder": (.1, .8), "right_shoulder": (.2, .8),
                               "left_hip": (.1, 1), "right_hip": (.2, 1)})
    estimator = Mock()
    estimator.estimate.side_effect = [refined, wrong_player]
    make_estimator = Mock(return_value=estimator)
    monkeypatch.setattr(pose, "MediaPipePoseBackend", make_estimator)

    result = pose.refine_sequences("clip", sequences)
    make_estimator.assert_called_once_with(image_mode=True)
    estimator.close.assert_called_once()
    crops = [c.args[0] for c in estimator.estimate.call_args_list]
    assert [(im.shape, im[0, 0, 0]) for im in crops] == [((60, 60, 3), 10), ((60, 50, 3), 110)]
    frame = result[2].frames[0]
    assert len(frame.landmarks) == 33
    point = frame.point("right_index")
    assert (point.x, point.y, point.z, point.visibility) == pytest.approx((.25, .575, .075, .8))
    assert frame.point("right_wrist") == original.point("right_wrist")
    assert (frame.frame_index, frame.timestamp, frame.width, frame.height) == (0, 0, 160, 80)
    assert list(result) == [2, 5] and result[2].frames[1] == gap and result[5] == sequences[5]
    assert original.point("right_index") is None


def test_local_mediapipe_refinement_keeps_original_on_blank_crops(monkeypatch):
    image = np.zeros((160, 160, 3), np.uint8)
    monkeypatch.setattr(pose, "read_video", lambda _: (row for row in [(0, 0., image)]))
    frame = _frame(0, {"left_shoulder": (.22, .25), "right_shoulder": (.48, .25),
                       "left_hip": (.22, .75), "right_hip": (.48, .75)}, height=160)
    sequence = PoseSequence([frame], 30, 160, 160)
    assert pose.refine_sequences("clip", {1: sequence, 2: sequence}) == {1: sequence, 2: sequence}


@pytest.mark.parametrize("view", ["front", "rear", "profile", "profile-depth", "profile-occluded"])
@pytest.mark.parametrize("label", ["forehand", "backhand"])
def test_segmentation_labels_by_view(view, label):
    frames = []
    for i in range(36):
        progress = (1 + tanh((i - 17) / 3)) / 2
        wrist_x = .66 - .29 * progress if label == "forehand" else .42 + .25 * progress
        right, left, depth = (.6, .4, 0), (.4, .4, 0), 0
        if view == "rear":
            right, left, wrist_x = (.4, .4, 0), (.6, .4, 0), 1 - wrist_x
        elif view in {"profile", "profile-occluded"}:
            right, left = (.507, .4, 0), (.493, .4, 0)
            wrist_x = (.38 if label == "forehand" else .54) + .25 * progress
        elif view == "profile-depth":
            right, left = (.507, .4, .12), (.493, .4, -.12)
            depth, wrist_x = wrist_x - .5, .43 + .19 * progress
        points = {"right_shoulder": right, "right_elbow": (.5, .48),
                  "right_wrist": (wrist_x, .55, depth)}
        if view != "profile-occluded":
            points["left_shoulder"] = left
        frames.append(_frame(i, points))
    strokes = segment_strokes(PoseSequence(frames), SegmentationConfig(side="right"))
    assert [(stroke.active_side, stroke.label) for stroke in strokes] == [("right", label)]


def test_segmentation_filters_short_displacement_and_applies_cooldown_after_rejecting_jump():
    def sequence(first_swing):
        return PoseSequence([_frame(i, {"right_wrist": (.25 + first_swing(i)
                                                        + .12 * (1 + tanh((i - 20) / 2)), .55)})
                             for i in range(45)])

    seq = sequence(lambda i: .07 * (1 + tanh((i - 11) / 2)))
    assert len(segment_strokes(seq, SegmentationConfig(min_interval=.1))) == 2
    cooled = segment_strokes(seq)
    assert len(cooled) == 1 and abs(cooled[0].impact_frame - 20) <= 1

    seq = sequence(lambda i: .24 if i >= 11 else 0)
    filtered = segment_strokes(seq)
    assert len(filtered) == 1 and abs(filtered[0].impact_frame - 20) <= 1
    assert not segment_strokes(seq, SegmentationConfig(min_displacement=.5))


@pytest.mark.parametrize("source", [_synthetic_sequence, lambda: _demo_player(False)])
@pytest.mark.parametrize("smoothed", [False, True])
def test_synthetic_demo_labels_and_closed_phases(source, smoothed):
    sequence = source()
    strokes = segment_strokes(smooth_sequence(sequence) if smoothed else sequence)
    assert [s.label for s in strokes] == ["forehand", "backhand", "forehand"]
    tolerance = 3 if smoothed else 1
    assert all(abs(s.impact_frame - i) <= tolerance for s, i in zip(strokes, (15, 45, 75)))
    assert all(a.end_frame < b.start_frame for a, b in zip(strokes, strokes[1:]))
    for stroke in strokes:
        covered = [i for lo, hi in stroke.phases.values() for i in range(lo, hi + 1)]
        assert covered == list(range(stroke.start_frame, stroke.end_frame + 1))
