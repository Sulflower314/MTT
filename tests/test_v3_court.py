import json

import cv2
import numpy as np
import pytest

from mtt.ball import TableConfig
from mtt.court import detect_court
from mtt.models import CourtGeometry, dataclass_to_dict


_WIDTH, _HEIGHT = 640, 360
_WHITE = (240, 240, 240)


def _gym():
    frame = np.full((_HEIGHT, _WIDTH, 3), (174, 169, 155), np.uint8)
    frame[290:] = (85, 89, 150)
    return frame


def _table(frame, corners, color, net_posts=None):
    quad = np.array(corners, np.int32)
    cv2.fillConvexPoly(frame, quad, color)
    cv2.polylines(frame, [quad], True, _WHITE, 2)
    if net_posts:
        cv2.line(frame, *net_posts, _WHITE, 2)


def _write_video(workspace, frames):
    path = workspace / "court.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (_WIDTH, _HEIGHT))
    try:
        assert writer.isOpened()
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return path


def _contains(rect, x, y):
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


@pytest.mark.parametrize("color", [(157, 79, 27), (70, 124, 36), (69, 68, 65)], ids=["blue", "green", "gray"])
def test_side_table_median_background_and_retreat(workspace, color):
    background = _gym()
    _table(background, [(180, 185), (458, 184), (476, 232), (159, 235)], color,
           ((318, 168), (317, 214)))
    frames = []
    for index in range(40):
        frame = background.copy()
        # 深灰遮挡横过台面，两侧在多数采样帧可见。
        x = 65 + 12 * index
        cv2.rectangle(frame, (x, 110), (x + 76, 319), (53, 49, 52), -1)
        frames.append(frame)

    court = detect_court(_write_video(workspace, frames))

    assert (court.width, court.height, court.source, court.orientation) == (640, 360, "auto", "side")
    assert court.confidence >= .55
    json.dumps(dataclass_to_dict(court), allow_nan=False)
    assert court.table_bbox == pytest.approx((159, 184, 476, 235), abs=9)
    assert len(court.table_polygon) == 4
    assert len(court.net_posts) == 2
    assert court.net_x == pytest.approx(318, abs=9)
    assert min(y for _, y in court.net_posts) == pytest.approx(168, abs=9)
    left, right = court.player_zones
    assert _contains(left, 115, 153) and _contains(right, 520, 153)
    assert not _contains(left, 520, 153) and not _contains(right, 115, 153)
    envelope = court.ball_envelope
    assert _contains(envelope, 67, 143) and _contains(envelope, 558, 186)
    assert _contains(envelope, 320, 83)
    assert not _contains(envelope, 320, 12) and not _contains(envelope, 320, 340)


def test_end_view_uses_trapezoid_and_raised_net(workspace):
    frame = _gym()
    _table(frame, [(277, 143), (365, 143), (443, 253), (198, 253)], (65, 127, 39),
           ((253, 152), (389, 152)))
    # 台面长向白线可与真正横向球网同时出现。
    cv2.line(frame, (321, 144), (321, 252), _WHITE, 2)
    court = detect_court(_write_video(workspace, [frame] * 6))

    assert (court.source, court.orientation) == ("auto", "end")
    assert court.confidence >= .55
    assert court.table_bbox == pytest.approx((198, 143, 443, 253), abs=10)
    assert court.net_top_y == pytest.approx(152, abs=5)
    assert sorted(x for x, _ in court.net_posts) == pytest.approx((255, 386), abs=13)
    far, near = court.player_zones
    assert _contains(far, 320, 98) and _contains(near, 320, 290)
    assert not _contains(far, 320, 290) and not _contains(near, 320, 98)
    assert _contains(court.ball_envelope, 320, 286)
    assert not _contains(court.ball_envelope, 320, 345)


def test_neighbor_is_excluded_from_ball_envelope(workspace):
    frame = _gym()
    _table(frame, [(110, 181), (404, 181), (427, 232), (93, 232)], (165, 71, 28),
           ((257, 168), (258, 215)))
    _table(frame, [(491, 180), (616, 180), (623, 216), (482, 216)], (75, 123, 35),
           ((553, 173), (553, 206)))
    court = detect_court(_write_video(workspace, [frame] * 6))

    assert court.table_bbox == pytest.approx((93, 181, 427, 232), abs=9)
    assert _contains(court.ball_envelope, 449, 189)
    assert court.ball_envelope[2] < 482


@pytest.mark.parametrize("with_table", [True, False], ids=["clipped_table", "barrier_only"])
def test_blue_barrier_with_white_logos(workspace, with_table):
    frame = _gym()
    cv2.rectangle(frame, (4, 138), (639, 212), (201, 96, 34), -1)
    cv2.line(frame, (5, 138), (638, 138), _WHITE, 2)
    for x in (25, 154, 283, 412, 541):
        cv2.putText(frame, "CLUB", (x, 186), cv2.FONT_HERSHEY_SIMPLEX, .72, _WHITE, 2)
    if with_table:
        _table(frame, [(285, 199), (735, 203), (746, 271), (254, 246)], (208, 139, 160),
               ((457, 180), (433, 237)))
    court = detect_court(_write_video(workspace, [frame] * 6))

    if with_table:
        assert court.source == "auto" and court.orientation == "side"
        assert court.table_bbox == pytest.approx((254, 199, 639, 266), abs=9)
        assert .45 <= court.confidence <= .68
        assert _contains(court.player_zones[0], 229, 143)
        assert not _contains(court.ball_envelope, 100, 330)
    else:
        assert court.source == "fallback" and court.confidence < .4


def test_partial_calibration_and_roi_precedence(workspace):
    frame = _gym()
    _table(frame, [(143, 182), (503, 182), (525, 234), (124, 236)], (157, 76, 29),
           ((321, 159), (322, 213)))
    path = _write_video(workspace, [frame] * 6)
    auto = detect_court(path)
    partial = detect_court(path, TableConfig(net_x=335, net_top_y=166))
    resized = detect_court(path, TableConfig(length_px=280, table_y=212))
    manual = detect_court(path, TableConfig(net_x=310, net_top_y=160, table_y=210, length_px=280),
                          court_roi=(100, 179, 540, 251))

    assert partial.source == "manual"
    assert (partial.net_x, partial.net_top_y) == (335, 166)
    assert partial.table_bbox == auto.table_bbox
    assert partial.table_y == auto.table_y
    assert resized.table_bbox[2] - resized.table_bbox[0] == pytest.approx(280, abs=.01)
    assert resized.table_y == 212
    assert (manual.net_x, manual.net_top_y, manual.table_y) == (310, 160, 210)
    assert manual.table_bbox == (100., 179., 540., 251.)
    assert manual.source == "manual" and manual.confidence >= .70


def test_fallback_and_manual_roi_on_unmarked_video(workspace):
    path = _write_video(workspace, [_gym()] * 6)
    court = detect_court(path, TableConfig())

    assert isinstance(court, CourtGeometry)
    assert court.source == "fallback" and court.confidence < .4
    assert len(court.player_zones) == 2
    assert _contains(court.ball_envelope, 75, 115) and _contains(court.ball_envelope, 565, 261)
    partial = detect_court(path, TableConfig(net_x=282, net_top_y=240))
    assert partial.source == "fallback" and partial.confidence < .4
    assert partial.net_x == 282 and 240 == partial.net_top_y < partial.table_y
    manual = detect_court(path, court_roi=(350, 160, 650, 220))
    assert manual.source == "manual" and manual.table_bbox == (350., 160., 640., 220.)
    assert len(manual.table_polygon) == 4
    assert _contains(manual.ball_envelope, 639, 212)


def test_unreadable_video_and_invalid_calibration(workspace):
    court = detect_court(workspace / "missing.mp4")
    assert court == CourtGeometry(0, 0)

    path = _write_video(workspace, [_gym()])
    with pytest.raises(ValueError, match="网顶"):
        detect_court(path, TableConfig(net_top_y=200, table_y=198))
    with pytest.raises(ValueError, match="相交"):
        detect_court(path, court_roi=(650, 160, 700, 220))


def test_clipped_violet_table_and_blue_barrier(workspace):
    frame = _gym()
    cv2.rectangle(frame, (0, 191), (639, 272), (202, 91, 26), -1)
    for x in (20, 200, 380):
        cv2.putText(frame, "CLUB", (x, 234), cv2.FONT_HERSHEY_SIMPLEX, .8, _WHITE, 2)
    _table(frame, [(260, 252), (613, 230), (670, 296), (590, 302)], (160, 105, 129))
    path = _write_video(workspace, [frame] * 6)
    court = detect_court(path)

    assert court.source == "auto" and court.orientation == "side"
    x1, y1, x2, y2 = court.table_bbox
    assert .37 * court.width <= x1 <= .62 * court.width
    assert .62 * court.height <= y1 <= .77 * court.height
    assert x2 >= .98 * court.width and .80 * court.height <= y2 <= .91 * court.height
    assert len(court.table_polygon) == 4 and .45 <= court.confidence <= .68
    assert _contains(court.player_zones[0], .39 * court.width, .56 * court.height)
