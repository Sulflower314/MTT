import math
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from mtt import pose, video
from mtt import court as court_module
from mtt.models import ComputeConfig, CourtGeometry, Landmark, PoseFrame
from mtt.pipeline import _synthetic_sequence
from mtt.tracker import PlayerTracker, preview_players, stable_sequences


WIDTH, HEIGHT = 640, 480
FPS = 30
RED, BLUE, GREEN = (0, 0, 255), (255, 0, 0), (0, 255, 0)


def person(x, index=0, *, y=.53, size=1, swing=0, visibility=1):
    points = [Landmark(0, 0, visibility=0) for _ in range(33)]
    coords = {0: (0, -.25), 11: (-.055, -.14), 12: (.055, -.14),
              15: (-.08, .015), 16: (.08 + swing, .015),
              23: (-.045, .06), 24: (.045, .06), 25: (-.048, .16), 26: (.048, .16),
              27: (-.052, .29), 28: (.052, .29)}
    for k, (dx, dy) in coords.items():
        points[k] = Landmark(x + size * dx, y + size * dy, visibility=visibility)
    return PoseFrame(index, index / FPS, points, WIDTH, HEIGHT)


def court_side(confidence=.95):
    return CourtGeometry(WIDTH, HEIGHT, confidence=confidence, orientation="side",
                         player_zones=((.14 * WIDTH, .2 * HEIGHT, .44 * WIDTH, HEIGHT),
                                       (.57 * WIDTH, .2 * HEIGHT, .9 * WIDTH, HEIGHT)),
                         source="manual")


def outfit(*subjects):
    canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for frame, upper, lower in subjects:
        shoulder, hip, knee = (frame.landmarks[k] for k in (11, 23, 25))
        right = frame.landmarks[12].x
        x1, x2 = round(WIDTH * shoulder.x), round(WIDTH * right)
        y1, y2, y3 = (round(HEIGHT * p.y) for p in (shoulder, hip, knee))
        canvas[y1:y2, x1:x2] = upper
        canvas[y2:y3, x1:x2] = lower
    return canvas


def swing(i):
    return .09 * math.sin(i * math.tau / 18)


def test_sustained_swing_selects_both_ends_over_referee_passerby_and_spectator():
    court = court_side()
    tracker = PlayerTracker(FPS, court=court)
    history = []
    for i in range(90):
        left = person(.26, i, size=.72, swing=swing(i))
        right = person(.69, i, size=.80, swing=swing(i + 3))
        referee = person(.42, i, swing=swing(i) if 20 <= i < 26 else 0)
        spectator = person(.51, i, y=.38, size=.30, swing=swing(i))
        people = [referee, right, spectator, left]
        if 25 <= i < 36:
            people.append(person(.86, i, swing=swing(i), size=.8))
        history.append(tracker.update(i, people))
    sequences = stable_sequences(history, FPS, WIDTH, HEIGHT, court=court, max_players=2)
    assert [seq.frames[-1].landmarks[0].x for seq in sequences.values()] == [.26, .69]
    assert all(len(seq.frames) == 90 for seq in sequences.values())


def test_end_view_uses_depth_zones_with_a_small_far_player():
    court = CourtGeometry(WIDTH, HEIGHT, confidence=.94, orientation="end", source="auto",
                          player_zones=((130, 90, 505, 215), (115, 360, 520, 480)))
    tracker = PlayerTracker(court=court)
    history = []
    for i in range(78):
        near = person(.48, i, y=.69, size=.94, swing=swing(i))
        far = person(.55, i, y=.32, size=.24, swing=swing(i))
        viewer = person(.22, i, y=.48, size=.45)
        history.append(tracker.update(i, [far, viewer, near]))
    sequences = stable_sequences(history, FPS, WIDTH, HEIGHT, court=court, max_players=2)
    assert sequences[1].frames[-1] is near
    assert sequences[2].frames[-1] is far


def test_weak_layout_allows_two_active_players_on_same_estimated_side():
    court = court_side(confidence=.20)
    tracker = PlayerTracker(court=court)
    history = []
    for i in range(60):
        left = person(.22, i, size=.65, swing=swing(i))
        right = person(.40, i, size=.65, swing=swing(i + 4))
        viewer = person(.74, i)
        history.append(tracker.update(i, [viewer, right, left]))
    sequences = stable_sequences(history, FPS, WIDTH, HEIGHT, court=court, max_players=2)
    assert sequences[1].frames[-1] is left
    assert sequences[2].frames[-1] is right


def test_cropped_court_retains_centered_single_player_in_three_frames():
    court = CourtGeometry(WIDTH, HEIGHT, confidence=.85, source="auto",
                          table_bbox=(400, 220, 639, 285), player_zones=((40, 200, 200, 450),))
    tracker = PlayerTracker(court=court)
    first, last = person(.5), person(.5, 2)
    history = [tracker.update(0, [first]), tracker.update(1, []), tracker.update(2, [last])]
    info = {}
    result = stable_sequences(history, FPS, WIDTH, HEIGHT, court=court, max_players=2, info=info)
    assert list(result) == [1]
    assert result[1].frames[0] is first
    assert result[1].frames[1] == PoseFrame(1, 1 / FPS, [], WIDTH, HEIGHT)
    assert result[1].frames[2] is last
    assert info["locked_players"] == []


@pytest.mark.parametrize("frame_count", [0, 3])
def test_empty_detection_does_not_create_player(frame_count):
    court = court_side()
    info = {"locked_players": [9]}
    tracker = PlayerTracker(court=court)
    history = [tracker.update(i, []) for i in range(frame_count)]
    assert stable_sequences(history, FPS, WIDTH, HEIGHT, court=court, info=info) == {}
    assert info["locked_players"] == []


def legacy_person(x, index=0):
    source = _synthetic_sequence(1).frames[0]
    return PoseFrame(index, index / FPS,
                     [Landmark(p.x + x - .5, p.y, visibility=p.visibility)
                      for p in source.landmarks], WIDTH, HEIGHT)


def test_kalman_continues_across_crossing_and_missing_measurement():
    tracker = PlayerTracker()
    history = []
    for i in range(11):
        a, b = legacy_person(.25 + i * .05, i), legacy_person(.75 - i * .05, i)
        matches = tracker.update(i, [b] if i == 5 else [b, a])
        if i == 5:
            assert matches == {}
        else:
            assert matches[1] is a and matches[2] is b
        history.append(matches)
    tracks = stable_sequences(history, FPS, WIDTH, HEIGHT)
    assert tracks[1].frames[5].landmarks == []
    assert tracks[1].frames[-1].point("nose").x == pytest.approx(.75)
    for axis in tracker.active[1].filters:
        assert axis.statePost.shape == (2, 1)
        assert axis.measurementMatrix.shape == (1, 2)
        assert axis.statePost.dtype == axis.measurementMatrix.dtype == np.float32


def test_legacy_discards_flash_edges_and_tiny_subjects():
    tracker = PlayerTracker()
    history = []
    for i in range(10):
        people = [legacy_person(.85 if i == 6 else .2, i), person(.01, i), person(.55, i, size=.1)]
        history.append(tracker.update(i, people))
        assert len(history[-1]) == 1
    tracks = stable_sequences(history, FPS, WIDTH, HEIGHT)
    assert list(tracks) == [1]
    assert not tracks[1].frames[6].landmarks
    assert tracks[1].frames[7].point("nose").x == pytest.approx(.2)


def test_legacy_reid_breaks_ambiguous_match_and_calls_face_hook():
    hook = Mock(return_value=None)
    tracker = PlayerTracker(enable_reid=True, face_hook=hook)
    frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    frame[:, :WIDTH // 2] = RED
    frame[:, WIDTH // 2:] = BLUE
    tracker.update(0, [legacy_person(.4), legacy_person(.6)], frame)
    tracker.update(1, [], frame)
    red, blue = legacy_person(.55, 2), legacy_person(.45, 2)
    matches = tracker.update(2, [blue, red], frame[:, ::-1].copy())
    assert matches[1] is red and matches[2] is blue
    assert hook.call_count == 4
    PlayerTracker(face_hook=hook).update(0, [red], frame)
    assert hook.call_count == 4


def test_lower_clothing_distinguishes_two_identical_shirts_at_reentry():
    court = court_side()
    tracker = PlayerTracker(court=court)
    for i in range(3):
        a, b = person(.36, i), person(.64, i)
        tracker.update(i, [b, a], outfit((a, RED, BLUE), (b, RED, GREEN)))
    assert all(t.profile.locked for t in tracker.active.values())
    for i in range(3, 45):
        assert tracker.update(i, []) == {}
    a, b = person(.62, 45), person(.38, 45)
    result = tracker.update(45, [b, a], outfit((a, RED, BLUE), (b, RED, GREEN)))
    assert result[1] is a and result[2] is b


@pytest.mark.parametrize("gap, reconnects", [(54, True), (55, False)])
def test_reconnect_is_limited_to_1_8_seconds(gap, reconnects):
    tracker = PlayerTracker(court=court_side())
    for i in range(3):
        a = person(.3, i)
        tracker.update(i, [a], outfit((a, RED, BLUE)))
    for i in range(3, gap + 2):
        tracker.update(i, [])
    a = person(.31, gap + 2)
    result = tracker.update(gap + 2, [a], outfit((a, RED, BLUE)))
    assert list(result) == [1 if reconnects else 2]


def test_only_high_confidence_clear_clothing_updates_locked_template():
    tracker = PlayerTracker(court=court_side())
    for i in range(3):
        a = person(.3, i)
        tracker.update(i, [a], outfit((a, RED, BLUE)))
    track = tracker.active[1]
    locked_upper = track.anchor[0].copy()
    a = person(.3, 3, visibility=.68)
    tracker.update(3, [a], outfit((a, RED, BLUE)))
    assert track.profile.samples == 3
    a, b = person(.3, 4), person(.36, 4)
    tracker.update(4, [b, a], outfit((b, RED, BLUE), (a, RED, BLUE)))
    assert track.profile.samples == 3
    a = person(.21, 5)
    image = outfit((a, RED, BLUE))
    image[round(.39 * HEIGHT):round(.59 * HEIGHT),
          round(.181 * WIDTH):round(.194 * WIDTH)] = (0, 100, 255)
    assert tracker.update(5, [a], image)[1] is a
    assert track.profile.samples == 4
    np.testing.assert_array_equal(track.anchor[0], locked_upper)
    assert 0 < np.abs(track.profile.upper - locked_upper).sum() < .025


def test_preview_number_selection_and_locked_number_survive_later_entry():
    court = court_side()
    tracker = PlayerTracker(court=court)
    info, history = {}, []
    for i in range(9):
        middle, right = person(.45, i), person(.74, i)
        people = [right, middle] if i == 0 else [right, person(.20, i), middle]
        history.append(tracker.update(i, people, outfit((right, RED, BLUE), (middle, GREEN, RED))))
    chosen = stable_sequences(history, FPS, WIDTH, HEIGHT, court=court, max_players=1,
                              preview_ids=(2,), info=info)
    assert list(chosen) == [2] and chosen[2].frames[-1] is right
    assert info["locked_players"] == [2]


@pytest.mark.parametrize("returns_image", [False, True])
def test_preview_draws_court_and_sorted_ids_using_local_backend(monkeypatch, returns_image):
    court = court_side()
    court.net_posts = ((305, 220), (335, 230))
    detect_court = Mock(return_value=court)
    monkeypatch.setattr(court_module, "detect_court", detect_court)
    bgr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    frames_closed = Mock()

    def read_frames(path):
        try:
            yield 0, 0, bgr
            yield 1, 1 / FPS, bgr
        finally:
            frames_closed()

    monkeypatch.setattr(video, "read_video", read_frames)
    backend = Mock()
    backend.estimate.return_value = [person(.78), person(.03), person(.21), person(.51)]
    monkeypatch.setitem(pose._BACKENDS, "preview-test", lambda: backend)
    text = Mock(wraps=cv2.putText)
    monkeypatch.setattr(cv2, "putText", text)

    def draw_court(image, geometry):
        assert geometry is court
        if returns_image:
            image = image.copy()
        cv2.line(image, *geometry.net_posts, GREEN, 2)
        if returns_image:
            return image

    draw_court = Mock(wraps=draw_court)
    monkeypatch.setattr(video, "draw_court", draw_court, raising=False)
    config = ComputeConfig(max_players=1, court_roi=(120, 210, 520, 280))
    image, ids, geometry = preview_players("test.mp4", config=config, table="table",
                                           backend="preview-test")
    assert ids == [1, 2, 3] and geometry is court
    assert [call.args[1] for call in text.call_args_list] == ["1", "2", "3"]
    assert [call.args[2][0] for call in text.call_args_list] == sorted(
        call.args[2][0] for call in text.call_args_list)
    assert image.shape == bgr.shape and image.any() and not bgr.any()
    assert tuple(image[225, 320]) == GREEN
    draw_court.assert_called_once()
    backend.estimate.assert_called_once_with(bgr, 0)
    backend.close.assert_called_once_with()
    frames_closed.assert_called_once_with()
    detect_court.assert_called_once_with("test.mp4", table="table", court_roi=config.court_roi)


def test_preview_accepts_later_frame_and_closes_backend_on_error(monkeypatch):
    mock_frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)

    def read_frames(path):
        yield 0, 0, mock_frame
        yield 1, 1 / FPS, mock_frame

    monkeypatch.setattr(video, "read_video", read_frames)
    monkeypatch.setattr(court_module, "detect_court", lambda *args, **kwargs: court_side())
    backend = Mock()
    backend.estimate.side_effect = RuntimeError("本地推理失败")
    monkeypatch.setitem(pose._BACKENDS, "preview-error", lambda: backend)
    with pytest.raises(RuntimeError, match="本地推理失败"):
        preview_players("test.mp4", 1, backend="preview-error")
    backend.estimate.assert_called_once_with(mock_frame, 33)
    backend.close.assert_called_once_with()
    with pytest.raises(ValueError, match="没有第 2 帧"):
        preview_players("test.mp4", 2, backend="preview-error")
