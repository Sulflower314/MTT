import cv2
import numpy as np
import pytest

from mtt import video
from mtt.court import detect_court, fuse_polygons, validate_polygon


def _write_video(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    assert writer.isOpened()
    try:
        for _ in range(3):
            frame = np.zeros((120, 160, 3), np.uint8)
            frame[20:100, 30:130] = (40, 120, 180)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_read_video_crop_is_contiguous_and_local(workspace):
    path = _write_video(workspace / "crop.avi")
    rows = list(video.read_video(path, crop_rect=(20, 10, 140, 110)))
    assert len(rows) == 3
    assert rows[0][2].shape == (100, 120, 3)
    assert rows[0][2].flags.c_contiguous
    assert rows[0][2][0, 0].tolist() == [0, 0, 0]


def test_manual_ordered_table_and_net_polygon(workspace):
    path = _write_video(workspace / "manual.avi")
    table = [(30, 30), (130, 30), (140, 90), (20, 90)]
    net = [(75, 34), (85, 34), (85, 90), (75, 90)]
    result = detect_court(path, table_polygon=table, net_polygon=net)
    assert result.source == "manual"
    assert result.table_polygon == tuple(table)
    assert tuple(result.net_polygon) == tuple(net)
    assert result.net_posts == tuple(net[:2])
    assert result.table_y == pytest.approx(90)


def test_polygon_validation_and_median_fusion():
    with pytest.raises(ValueError):
        validate_polygon([(0, 0), (1, 1), (2, 2), (3, 3)], "球台")
    fused = fuse_polygons([
        [(0, 0), (10, 0), (10, 10), (0, 10)],
        [(2, 2), (12, 2), (12, 12), (2, 12)],
        [(1, 1), (11, 1), (11, 11), (1, 11)],
    ])
    assert fused == ((1.0, 1.0), (11.0, 1.0), (11.0, 11.0), (1.0, 11.0))
