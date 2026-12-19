from collections import defaultdict

import cv2
import numpy as np
import pytest

from mtt import court, video
from mtt.models import (
    BallPoint, BallTrack, CourtGeometry, FrameSpan, Landmark, PoseFrame, PoseSequence,
    RallySegment, SceneSegment, Stroke, TimelineMap, VideoInfo,
)


def _write_video(path, frames, fps, codec="mp4v"):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
    try:
        assert writer.isOpened()
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return path


@pytest.fixture
def numbered_video(workspace):
    fps = 10
    frames = [np.full((120, 200, 3), (20 + 2*i, 40 + i, 55 + i), np.uint8)
              for i in range(90)]
    for i, frame in enumerate(frames):
        cv2.putText(frame, str(i), (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (230, 220, 240), 2)
    return _write_video(workspace / "编号.mp4", frames, fps), fps


def test_probe_seek_and_read_range(numbered_video):
    path, fps = numbered_video
    reference = list(video.read_video(path))
    assert video.probe_video(path) == VideoInfo(fps, 90, 200, 120)
    np.testing.assert_array_equal(video.read_frame_at(path), reference[0][2])
    np.testing.assert_array_equal(video.read_frame_at(path, 73), reference[73][2])
    np.testing.assert_array_equal(video.read_frame_at(path, time_sec=7.39), reference[73][2])
    for row, expected in zip(video.read_video_range(path, 73, 79), reference[73:79], strict=True):
        assert row[:2] == expected[:2]
        np.testing.assert_array_equal(row[2], expected[2])
    assert [i for i, _, _ in video.read_video_range(path, FrameSpan(88, 90))] == [88, 89]
    assert [i for i, _, _ in video.read_video_range(path, start_frame=88, end_frame=90)] == [88, 89]
    with pytest.raises(ValueError):
        video.read_frame_at(path, time_sec=90 / fps)
    with pytest.raises(ValueError):
        video.read_frame_at(path, -1)
    with pytest.raises(ValueError):
        video.read_frame_at(path, 0, 0)


@pytest.mark.parametrize("landing", ["previous_keyframe", "overshoot", "unrecoverable_overshoot"])
def test_seek_calibrates_after_grab(numbered_video, monkeypatch, landing):
    path, fps = numbered_video

    class Capture:
        next_frame = 0
        reported_seek = None
        released = False
        reopened = 0

        def isOpened(self):
            return True

        def release(self):
            self.released = True

        def open(self, *_):
            self.reopened += 1
            self.next_frame = 0
            return True

        def set(self, prop, index):
            assert prop == cv2.CAP_PROP_POS_FRAMES
            self.reported_seek = index
            if landing == "previous_keyframe":
                self.next_frame = index // 12 * 12
            elif landing == "overshoot":
                self.next_frame = index + 18
            else:
                self.next_frame = 88
            return True

        def get(self, prop):
            return {
                cv2.CAP_PROP_FPS: fps,
                cv2.CAP_PROP_FRAME_COUNT: 90,
                cv2.CAP_PROP_FRAME_WIDTH: 2,
                cv2.CAP_PROP_FRAME_HEIGHT: 2,
                cv2.CAP_PROP_POS_FRAMES: self.reported_seek if self.reported_seek is not None else self.next_frame,
            }[prop]

        def grab(self):
            self.reported_seek = None
            self.next_frame += 1
            return True

        def retrieve(self):
            return True, np.full((2, 2, 3), self.next_frame - 1, np.uint8)

    capture = Capture()
    monkeypatch.setattr(video.cv2, "VideoCapture", lambda *_: capture)
    assert (video.read_frame_at(path, 76) == 76).all()
    assert capture.reopened == (landing == "unrecoverable_overshoot")
    assert capture.released


def test_read_spans_and_gap_threshold(numbered_video, monkeypatch):
    path, fps = numbered_video
    reference = list(video.read_video(path))
    sought = []
    seek = video._seek_and_grab

    def seek_spy(cap, source, index, rate):
        sought.append(index)
        return seek(cap, source, index, rate)

    monkeypatch.setattr(video, "_seek_and_grab", seek_spy)
    spans = (FrameSpan(1, 3), FrameSpan(28, 30), FrameSpan(56, 59), FrameSpan(59, 60))
    expected_indices = [1, 2, 28, 29, 56, 57, 58, 59]
    result = list(video.read_video_spans(path, spans))
    assert sought == [56]
    assert [i for i, _, _ in result] == expected_indices
    for index, seconds, image in result:
        assert seconds == index / fps
        np.testing.assert_array_equal(image, reference[index][2])
    assert list(path.parent.iterdir()) == [path]
    assert list(video.read_video_spans(path, [])) == []
    with pytest.raises(ValueError):
        list(video.read_video_spans(path, (FrameSpan(2, 4), FrameSpan(3, 5))))
    with pytest.raises(ValueError):
        list(video.read_video_range(path, 89, 91))


def test_sample_video_both_range_signatures(numbered_video):
    path, fps = numbered_video
    span = FrameSpan(4, 14)
    reference = list(video.read_video(path))
    expected = [4, 6, 7, 9, 11, 12]
    for sampled in (video.sample_video(path, 4, 14),
                    video.sample_video(path, 4, 14, sample_fps=6.0),
                    video.sample_video(path, frame_span=span, sample_fps=6.0)):
        result = list(sampled)
        assert [i for i, _, _ in result] == expected
        for index, seconds, image in result:
            assert seconds == index / fps
            np.testing.assert_array_equal(image, reference[index][2])
    assert [i for i, _, _ in video.sample_video(path, 4, 8, 20)] == [4, 5, 6, 7]
    assert [i for i, _, _ in video.sample_video(path, 4, 8, 0.001)] == [4]
    with pytest.raises(ValueError):
        list(video.sample_video(path, sample_fps=0))
    with pytest.raises(ValueError):
        list(video.sample_video(path, 4, 14, frame_span=span))


@pytest.mark.parametrize("mode", ["compact", "full"])
def test_annotated_timeline_modes(numbered_video, monkeypatch, mode):
    source, fps = numbered_video
    timeline = TimelineMap((FrameSpan(2, 7), FrameSpan(7, 9), FrameSpan(10, 12)), fps)
    kept = [2, 3, 4, 5, 6, 7, 8, 10, 11]
    sequences = {
        key: PoseSequence([PoseFrame(i, i/fps, [Landmark(.5, .5)], 200, 120) for i in kept],
                          fps, 200, 120)
        for key in (1, 3)
    }
    courts = (CourtGeometry(200, 120), CourtGeometry(200, 120, confidence=.8))
    scenes = [SceneSegment(1, 0, 6, 0, .6, court=courts[0]),
              SceneSegment(2, 6, 90, .6, 9, court=courts[1])]
    rallies = [RallySegment(n, 1 if start < 6 else 2, start, end, start/fps, end/fps)
               for n, (start, end) in enumerate(((0, 4), (4, 6), (6, 9), (9, 10), (10, 90)), 1)]
    rallies[3].selected = False
    ball = BallTrack([BallPoint(i, 10+4*i, 90) for i in range(13)], bounces=[1, 3, 6, 9])
    stroke = Stroke(10, 10, 11)
    headers, players, drawn_courts = [], [], []
    lines = defaultdict(list)
    put_text, line = cv2.putText, cv2.line

    def record_header(image, label, *args):
        if label.startswith("MTT"):
            headers.append(label)
        return put_text(image, label, *args)

    def record_line(image, start, end, *args):
        lines[len(headers) - 1].append(((start[0]-10)//4, (end[0]-10)//4))
        return line(image, start, end, *args)

    monkeypatch.setattr(cv2, "putText", record_header)
    monkeypatch.setattr(cv2, "line", record_line)
    monkeypatch.setattr(video, "_draw_player",
                        lambda _, pose, key, label, scale, locked: players.append((pose.frame_index, key, label, locked)))
    monkeypatch.setattr(video, "draw_court", lambda _, geometry: drawn_courts.append(geometry))
    target = source.with_name(f"{mode}.mp4")
    assert video.write_annotated_video(
        source, target, sequences[1], [stroke], sequences=sequences,
        ball=ball, locked_players=(3,), timeline=timeline, export_mode=mode,
        scenes=scenes, rallies=rallies, use_pipeline=(mode == "compact"),
    ) == target

    output_frames = kept if mode == "compact" else list(range(90))
    info = video.probe_video(target)
    assert (info.frame_count, info.fps) == (len(output_frames), fps)
    for index, image_row in enumerate(video.read_video(target)):
        original_index = output_frames[index]
        scene_id = 1 if original_index < 6 else 2
        rally_id = next(r.rally_id for r in rallies if r.start_frame <= original_index < r.end_frame)
        tenths = original_index % 10
        assert headers[index] == f"MTT   00:00:{original_index // 10:02d}.{tenths}00   CAM {scene_id}   RALLY {rally_id}"
        assert image_row[0] == index
    assert drawn_courts == [courts[i >= 6] for i in kept]
    assert players == [(i, key, (1, stroke) if key == 1 and i >= 10 else None, key == 3)
                       for i in kept for key in (1, 3)]
    assert {output_frames[index]: trails for index, trails in lines.items()} == {
        3: [(2, 3)], 5: [(4, 5)], 8: [(7, 8)], 11: [(10, 11)],
    }


def test_court_anchor_uses_late_scene_and_uniform_samples(workspace, monkeypatch):
    fps = 20
    frames = []
    background = np.full((360, 640, 3), (174, 169, 155), np.uint8)
    for i in range(90):
        frame = background.copy()
        if i >= 48:
            quad = np.array(((180, 185), (458, 184), (476, 232), (159, 235)), np.int32)
            cv2.fillConvexPoly(frame, quad, (157, 79, 27))
            cv2.polylines(frame, [quad], True, (240, 240, 240), 2)
            cv2.line(frame, (318, 168), (317, 214), (240, 240, 240), 2)
            x = 35 + 15 * (i-48)
            cv2.rectangle(frame, (x, 100), (x+64, 250), (53, 49, 52), -1)
        frames.append(frame)
    source = _write_video(workspace / "court.avi", frames, fps, codec="MJPG")
    assert court.detect_court(source).source == "fallback"

    sampled = []
    read_frames = court._read_frames

    def read_spy(cap, path, rate, indices):
        for row in read_frames(cap, path, rate, indices):
            sampled.append(int(row[0]))
            yield row

    monkeypatch.setattr(court, "_read_frames", read_spy)
    result = court.detect_court(source, anchor_frame=65, frame_span=FrameSpan(48, 88))
    assert result.source == "auto"
    assert result.table_bbox == pytest.approx((159, 184, 476, 235), abs=9)
    assert 7 <= len(sampled) <= 11
    assert sampled[0] == 48 and sampled[-1] == 85
    assert max(np.diff(sampled)) - min(np.diff(sampled)) <= 1
    sampled.clear()
    court.detect_court(source, anchor_frame=51, frame_span=FrameSpan(50, 54))
    assert sampled == [50, 51, 52, 53]


@pytest.mark.parametrize("white_edges", [0, 1, 4])
def test_same_hue_blue_table_requires_white_edges(workspace, white_edges):
    hsv = np.full((360, 640, 3), (109, 105, 110), np.uint8)
    quad = np.array(((170, 192), (432, 188), (459, 243), (152, 247)), np.int32)
    cv2.fillConvexPoly(hsv, quad, (109, 211, 177))
    if white_edges == 4:
        cv2.polylines(hsv, [quad], True, (0, 0, 240), 2)
    elif white_edges == 1:
        cv2.line(hsv, quad[0], quad[1], (0, 0, 240), 2)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    source = _write_video(workspace / "blue.avi", [image] * 8, 20, codec="MJPG")
    result = court.detect_court(source, anchor_frame=4)
    if white_edges == 4:
        assert result.source == "auto"
        assert result.table_bbox == pytest.approx((152, 188, 459, 247), abs=8)
    else:
        assert result.source == "fallback"
