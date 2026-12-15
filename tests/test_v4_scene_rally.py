from dataclasses import replace

import cv2
import numpy as np
import pytest

from mtt.models import ClipConfig, FrameSpan, SceneSegment
from mtt.rally import (
    _Activity, _Observation, _Shot, _activity, _find_plays, _make_rallies,
    _merge_plays, format_timecode, parse_timecode, scan_video_segments,
)
from mtt.scene import _camera_transform, _cut_score, _thumbnail


FPS = 24
SIZE = (320, 180)


def _court_frame(step=None, camera=0, solo=False):
    width, height = SIZE
    image = np.full((height, width, 3), ((48, 43, 36), (103, 105, 179))[camera], np.uint8)
    for row in range(12, height, 21):
        for col in range(9, width, 31):
            shade = 65 + (row + 4 * col) % 36
            cv2.rectangle(image, (col, row), (col+7, row+5), (shade, shade, shade), -1)
    shift = 12 * camera
    table = np.int32(((87+shift, 103), (233+shift, 99), (243+shift, 126), (77+shift, 131)))
    cv2.fillConvexPoly(image, table, ((165, 70, 22), (79, 131, 30))[camera])
    cv2.polylines(image, [table], True, (233, 233, 233), 2)
    cv2.line(image, (155+shift, 84), (164+shift, 114), (233, 233, 233), 2)
    for player, x in enumerate((61+shift, 261+shift)[:1 if solo else 2]):
        y = 104 + player * 5
        color = ((36, 173, 243), (194, 198, 36))[player]
        cv2.circle(image, (x, y-56), 9, color, -1)
        cv2.line(image, (x, y-43), (x, y-3), color, 16)
        cv2.line(image, (x, y-2), (x-10, y+34), color, 7)
        cv2.line(image, (x, y-2), (x+11, y+30), color, 7)
        direction = 1 if player == 0 else -1
        swing = 0 if step is None else (step + 6*player) % 14
        cv2.line(image, (x, y-32), (x+direction*(18+swing*2), y-12-swing*2), color, 9)
    if step is not None:
        cv2.circle(image, (100 + (step * 9) % 120, 83 - (step % 6) * 3), 4, (242, 242, 242), -1)
    return image


def _write(workspace, frames):
    path = workspace / "scan.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, SIZE)
    assert writer.isOpened()
    try:
        for image in frames:
            writer.write(image)
    finally:
        writer.release()
    return path


def _assert_coverage(result, start, end):
    for items in (result.scenes, result.rallies):
        assert items[0].start_frame == start
        assert items[-1].end_frame == end
        assert all(a.end_frame == b.start_frame for a, b in zip(items, items[1:]))
    assert [s.scene_id for s in result.scenes] == list(range(1, len(result.scenes)+1))
    assert [r.rally_id for r in result.rallies] == list(range(1, len(result.rallies)+1))
    scenes = {s.scene_id: s for s in result.scenes}
    for rally in result.rallies:
        scene = scenes[rally.scene_id]
        assert scene.start_frame <= rally.start_frame < rally.end_frame <= scene.end_frame


@pytest.mark.parametrize(("text", "seconds"), [
    (" 81.125 ", 81.125), (".125", .125), ("81:02.05", 4862.05), ("01:02:03.004", 3723.004),
])
def test_timecode_round_trip(text, seconds):
    assert parse_timecode(text) == pytest.approx(seconds)
    assert parse_timecode(format_timecode(seconds)) == pytest.approx(seconds)
    assert format_timecode(3599.9996) == "01:00:00.000"


@pytest.mark.parametrize("text", ["", "-0.5", "1:60", "1:60:00", "1::03", "nan", "1e6"])
def test_invalid_timecode(text):
    with pytest.raises(ValueError):
        parse_timecode(text)


def test_exact_cuts_coverage_preview_and_idle_skip(workspace):
    black = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    frames = [black] * 19 + [_court_frame(i) for i in range(47)]
    frames += [_court_frame()] * 73 + [_court_frame(i, 1) for i in range(55)]
    path = _write(workspace, frames)
    config = ClipConfig(start_sec=3/FPS, end_sec=190/FPS, skip_mode="smart",
                        min_rally_sec=.6, idle_gap_sec=.5, pad_before_sec=.15, pad_after_sec=.15)
    result = scan_video_segments(path, clip_config=config)
    _assert_coverage(result, 3, 190)
    assert [(s.start_frame, s.end_frame, s.kind) for s in result.scenes] == [
        (3, 19, "intro"), (19, 139, "playing"), (139, 190, "playing"),
    ]
    assert result.scenes[1].is_primary and result.scenes[2].identity_ambiguous
    assert all(s.court is not None and s.has_table for s in result.scenes[1:])
    selected = [r for r in result.rallies if r.selected]
    assert {r.scene_id for r in selected} == {2, 3}
    assert 19 <= result.recommended_preview_frame < 66
    assert 0 < result.kept_ratio < 1 and result.skipped_idle_sec >= 2
    assert selected[0].export_start_sec == 0
    assert selected[0].export_end_sec == selected[1].export_start_sec
    assert all(r.export_start_sec is None for r in result.rallies if not r.selected)

    off = scan_video_segments(path, clip_config=replace(config, skip_mode="off", export_mode="full"))
    assert off.kept_ratio == 1
    assert all(r.selected and r.export_start_sec == r.start_sec and r.export_end_sec == r.end_sec
               for r in off.rallies)
    assert [r.rally_id for r in off.rallies] == [r.rally_id for r in result.rallies]


def test_flash_and_camera_motion_do_not_create_cuts_or_rallies(workspace):
    static = _court_frame()
    white = np.full_like(static, 255)
    frames = []
    for i in range(81):
        dx, dy = i * .45, np.sin(i) * 1.6
        matrix = np.float32(((1, 0, dx), (0, 1, dy)))
        frames.append(cv2.warpAffine(static, matrix, SIZE, borderMode=cv2.BORDER_REFLECT))
    frames[24:26] = [white, white]
    path = _write(workspace, frames)
    result = scan_video_segments(path, ClipConfig(skip_mode="smart", min_rally_sec=.4))
    assert len(result.scenes) == 1
    assert all(not r.selected for r in result.rallies)
    assert any("90%" in warning for warning in result.warnings)
    assert any("没有保留" in warning for warning in result.warnings)


def test_closeup_and_repeated_native_motion_are_classified(workspace):
    closeup = np.full((SIZE[1], SIZE[0], 3), (143, 33, 189), np.uint8)
    cv2.ellipse(closeup, (160, 105), (77, 103), 0, 0, 360, (57, 180, 237), -1)
    frames = [_court_frame(i) for i in range(48)] + [closeup] * 27
    frames += [_court_frame(i, 1) for i in range(26) for _ in range(3)]
    result = scan_video_segments(_write(workspace, frames),
                                 ClipConfig(skip_mode="smart", min_rally_sec=.45))
    assert [s.kind for s in result.scenes] == ["playing", "closeup", "replay"]
    assert [s.start_frame for s in result.scenes] == [0, 48, 75]
    assert all(not r.selected for r in result.rallies if r.scene_id in (2, 3))


def test_global_flow_and_one_sided_activity():
    image = _court_frame()
    transform = np.float32(((1, 0, 5), (0, 1, -3)))
    a = _Observation(0, image)
    b = _Observation(4, cv2.warpAffine(image, transform, SIZE, borderMode=cv2.BORDER_REFLECT))
    estimate = _camera_transform(a.gray, b.gray)
    np.testing.assert_allclose(estimate[:, 2], [5, -3], atol=.5)
    assert _cut_score(a, b, estimate) == 0
    assert not _activity(a, b, estimate, ClipConfig()).onset
    assert _thumbnail(np.zeros((1080, 1920, 3), np.uint8)).shape[:2] == (480, 853)

    config = ClipConfig(preset="solo_multiball", min_rally_sec=.45)
    solo = [_Observation(i, _court_frame(i, solo=True)) for i in range(0, 40, 4)]
    actions = [_activity(x, y, _camera_transform(x.gray, y.gray), config)
               for x, y in zip(solo, solo[1:])]
    assert any(p.keep_smart for p in _find_plays(actions, FPS, config))


def test_hysteresis_short_hit_fast_threshold_and_match_gap():
    config = ClipConfig(skip_mode="smart", min_rally_sec=.6, idle_gap_sec=.25,
                        pad_before_sec=.1, pad_after_sec=.2)
    actions = [_Activity(4, 8, .9, True, True, True),
               _Activity(8, 12, 0, False, False, False)]
    actions += [_Activity(i, i+4, .3, True, True, False) for i in range(40, 56, 4)]
    actions += [_Activity(56, 60, 0, False, False, False)]
    actions += [_Activity(i, i+4, .6, True, True, False, True) for i in range(60, 80, 4)]
    actions += [_Activity(80, 84, 0, False, False, False)]
    actions += [_Activity(i, i+4, .6, True, True, False, True) for i in range(120, 140, 4)]
    # 在两段可合并回合中插入另一个独立、证据较弱的回合。
    actions += [_Activity(140, 144, 0, False, False, False)]
    actions += [_Activity(i, i+4, .3, True, True, False) for i in range(180, 200, 4)]
    shot = _Shot(0, 220)
    scene = SceneSegment(1, 0, 220, 0., 220/FPS, is_primary=True)
    plays = _find_plays(actions, FPS, config)
    assert [(p.start, p.end) for p in plays] == [(4, 8), (40, 80), (120, 140), (180, 200)]
    smart = _make_rallies([shot], [scene], [plays], config, FPS)
    fast = _make_rallies([shot], [scene], [plays], replace(config, skip_mode="fast"), FPS)
    assert any(r.selected and r.status == "suspected" and r.start_frame == 1 for r in fast)
    assert {r.rally_id for r in fast if r.selected} < {r.rally_id for r in smart if r.selected}
    match = replace(config, preset="match")
    merged = _merge_plays(_find_plays(actions, FPS, match), shot, match, FPS)
    assert [(p.start, p.end) for p in merged] == [(37, 85), (117, 145), (177, 205)]
    match = replace(match, idle_gap_sec=1.75)
    merged = _merge_plays(_find_plays(actions, FPS, match), shot, match, FPS)
    assert [(p.start, p.end) for p in merged] == [(37, 205)]


def test_explicit_selection_force_primary_and_preview_override(workspace):
    images = [_court_frame(i) for i in range(43)] + [_court_frame(i, 1) for i in range(41)]
    path = _write(workspace, images)
    config = ClipConfig(skip_mode="smart", min_rally_sec=.4, pad_before_sec=0, pad_after_sec=0,
                        start_sec=3/FPS, end_sec=81/FPS)
    force = (FrameSpan(0, 5), FrameSpan(4, 8), FrameSpan(41, 47), FrameSpan(79, 90))
    forced = scan_video_segments(path, replace(config, selected_rallies=(), force_keep_spans=force,
                                               preview_sec=200.))
    _assert_coverage(forced, 3, 81)
    assert forced.recommended_preview_frame == 80
    kept = {f for r in forced.rallies if r.selected for f in range(r.start_frame, r.end_frame)}
    assert kept == set(range(3, 8)) | set(range(41, 47)) | {79, 80}
    primary = next(s.scene_id for s in forced.scenes if s.is_primary)
    base = scan_video_segments(path, config)
    selected_ids = tuple(r.rally_id for r in base.rallies)
    result = scan_video_segments(path, replace(config, selected_rallies=selected_ids,
                                               force_keep_spans=force, scene_mode="primary_only"))
    assert all(r.selected == (r.scene_id == primary) for r in result.rallies)
    last = base.rallies[-1]
    explicit = scan_video_segments(path, replace(config, selected_rallies=(last.rally_id,),
                                                 force_keep_spans=force))
    kept = {f for r in explicit.rallies if r.selected for f in range(r.start_frame, r.end_frame)}
    assert kept == set(range(last.start_frame, last.end_frame)) | set(range(3, 8)) | set(range(41, 47)) | {79, 80}
    with pytest.raises(ValueError, match="回合编号"):
        scan_video_segments(path, replace(config, selected_rallies=(last.rally_id + 1,)))
    no_cuts = scan_video_segments(path, replace(config, detect_scene_cuts=False, skip_mode="off"))
    assert len(no_cuts.scenes) == 1 and no_cuts.kept_ratio == 1
