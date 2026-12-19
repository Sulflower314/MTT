from types import SimpleNamespace

import pytest

from mtt.pipeline import apply_crop_to_court, fuse_calibration_keyframes
from mtt.tracker import (keyframe_geometry_at, merge_keyframe_player_anchors,
                         translate_polygon, translate_rect)
from mtt.models import CourtGeometry


def _keyframe(frame_index, source="manual", scene_id=1, shift=0):
    return SimpleNamespace(
        frame_index=frame_index,
        time_sec=frame_index / 30,
        scene_id=scene_id,
        source=source,
        table_polygon=[(10 + shift, 10), (110 + shift, 10), (120 + shift, 80), (0 + shift, 80)],
        net_polygon=[(55 + shift, 20), (65 + shift, 20), (65 + shift, 70), (55 + shift, 70)],
        player_boxes={1: (20 + shift, 20, 40 + shift, 70)},
        handedness={1: "right"},
        selected_player_ids=(1,),
    )


def test_multiframe_fusion_prefers_manual_and_uses_vertex_median():
    result = fuse_calibration_keyframes([
        _keyframe(10, "local", shift=30),
        _keyframe(20, "manual", shift=0),
        _keyframe(30, "local", shift=10),
    ], scene_id=1)
    assert result["table_polygon"][0] == pytest.approx((10, 10))
    assert result["net_polygon"][1] == pytest.approx((65, 20))


def test_keyframe_anchor_merge_and_crop_translation():
    merged = merge_keyframe_player_anchors([_keyframe(1), _keyframe(2, shift=4)])
    assert merged["boxes"][1] == pytest.approx((22, 20, 42, 70))
    assert translate_polygon([(10, 20), (30, 40)], (5, 10, 100, 80)) == [(5.0, 10.0), (25.0, 30.0)]
    assert translate_rect((0, 0, 20, 30), (5, 10, 100, 80)) == (0.0, 0.0, 15.0, 20.0)


def test_moving_camera_uses_nearest_keyframe():
    result = keyframe_geometry_at([_keyframe(10, shift=0), _keyframe(50, shift=40)], 44)
    assert result["frame_index"] == 50
    assert result["table_polygon"][0] == (50, 10)


def test_crop_court_translates_all_geometry():
    court = CourtGeometry(
        200, 120,
        table_polygon=((20, 20), (180, 20), (190, 90), (10, 90)),
        table_bbox=(10, 20, 190, 90),
        table_y=90,
        net_x=100,
        net_top_y=50,
        net_posts=((90, 50), (110, 50)),
        player_zones=((0, 0, 20, 30),),
        ball_envelope=(10, 20, 190, 100),
    )
    cropped = apply_crop_to_court(court, (10, 10, 190, 110))
    assert cropped.width == 180 and cropped.height == 100
    assert cropped.table_polygon[0] == pytest.approx((10, 10))
    assert cropped.net_x == pytest.approx(90)
    assert cropped.table_y == pytest.approx(80)
    assert cropped.ball_envelope == pytest.approx((0, 10, 180, 90))
