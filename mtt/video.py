"""流式视频读写、骨架和阶段标注。"""

import math
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from .runtime import run_pipeline
from .models import MEDIAPIPE_LANDMARK_NAMES, PoseSequence

BONES = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23),
         (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
         (27, 31), (28, 32))


@contextmanager
def _capture(path):
    if not Path(path).is_file():
        raise RuntimeError(f"找不到视频：{path}")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频：{path}")
        yield cap
    finally:
        cap.release()


def _fps(cap):
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        raise RuntimeError("视频帧率无效")
    return fps


def video_fps(path):
    with _capture(path) as cap:
        return _fps(cap)


def read_video(path):
    with _capture(path) as cap:
        fps = _fps(cap)
        index = 0
        while True:
            ok, image = cap.read()
            if not ok:
                if not index:
                    raise RuntimeError(f"视频没有可解码帧：{path}")
                break
            yield index, index / fps, image
            index += 1


@contextmanager
def _writer(path, fps, width, height, codec="mp4v"):
    path.parent.mkdir(parents=True, exist_ok=True)
    if min(width, height) < 2 or fps <= 0:
        raise RuntimeError("视频尺寸或帧率无效")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
    try:
        if not writer.isOpened():
            raise RuntimeError(f"无法创建视频：{path}，请检查 {codec} 编码支持")
        yield writer
    finally:
        writer.release()
    with _capture(path) as cap:
        if not cap.read()[0]:
            raise RuntimeError(f"导出视频不可读：{path}")


def _skeleton(image, pose, synthetic=False):
    h, w = image.shape[:2]
    points = {}
    for i, name in enumerate(MEDIAPIPE_LANDMARK_NAMES):
        p = pose.point(name)
        if p and -1 < p.x < 2 and -1 < p.y < 2:
            points[i] = round(p.x * w), round(p.y * h)
    unit = max(1, round(min(h, w) / 240))
    for a, b in BONES:
        if a in points and b in points:
            color = (114, 83, 54) if synthetic else (90, 225, 177)
            cv2.line(image, points[a], points[b], color, unit * (9 if synthetic else 2), cv2.LINE_AA)
    if synthetic:
        if 0 in points:
            cv2.circle(image, points[0], 13 * unit, (127, 174, 223), -1, cv2.LINE_AA)
        if 16 in points:
            cv2.circle(image, points[16], 8 * unit, (76, 79, 207), -1, cv2.LINE_AA)
    else:
        for i in {k for pair in BONES for k in pair} & points.keys():
            cv2.circle(image, points[i], 3 * unit, (36, 123, 255), -1, cv2.LINE_AA)


def make_synthetic_video(path, sequence: PoseSequence, opponent=None) -> Path:
    path = Path(path)
    if not sequence.frames:
        raise RuntimeError("合成视频需要至少一帧")
    w, h = sequence.width, sequence.height
    with _writer(path, sequence.fps, w, h) as writer:
        for pose in sequence.frames:
            image = np.full((h, w, 3), (247, 244, 236), np.uint8)
            image[int(h * .92):] = (201, 219, 209)
            if opponent:
                image[:] = (66, 49, 32)
                image[390:] = (89, 75, 55)
                cv2.rectangle(image, (120, 287), (520, 306), (143, 112, 21), -1)
                cv2.line(image, (120, 287), (520, 287), (230, 230, 230), 2)
                for x in (170, 470):
                    cv2.line(image, (x, 306), (x, 402), (122, 113, 102), 10)
                cv2.line(image, (320, 287), (320, 264), (210, 202, 184), 4)
                other = opponent.frames[pose.frame_index]
                for person, color in ((pose, (175, 130, 40)), (other, (100, 75, 182))):
                    corners = [(round(person.landmarks[j].x*w), round(person.landmarks[j].y*h))
                               for j in (11, 12, 24, 23)]
                    cv2.fillConvexPoly(image, np.array(corners, np.int32), color)
                    _skeleton(image, person, synthetic=True)
                leg, t = divmod(pose.frame_index, 15)
                x = 145 + 350*t/15 if leg % 2 else 495 - 350*t/15
                # 每段飞行在对方半台第 10 帧弹台，第 15 帧触拍。
                if t <= 10:
                    y = 207 + 7.4*t + 1.7*t*(t-10)
                else:
                    y = 281 - 14.8*(t-10) + 1.7*(t-10)*(t-15)
                cv2.circle(image, (round(x), round(y)), 6, (0, 151, 255), -1, cv2.LINE_AA)
            else:
                _skeleton(image, pose, synthetic=True)
            writer.write(image)
    return path


def draw_court(image, court):
    """预览和导出共享同一组台网像素坐标。灰色表示低置信度。"""
    if court is None:
        return
    unit = max(1, round(min(image.shape[:2]) / 480))
    color = (245, 210, 80) if court.confidence >= .5 else (155, 155, 155)
    if court.table_polygon:
        polygon = np.rint(court.table_polygon).astype(np.int32)
        cv2.polylines(image, [polygon], True, color, unit, cv2.LINE_AA)
    if len(court.net_posts) == 2:
        a, b = np.rint(court.net_posts).astype(np.int32)
        cv2.line(image, a, b, (85, 207, 255), unit+1, cv2.LINE_AA)
        for x, y in (a, b):
            if court.table_y is not None and court.net_top_y is not None:
                base = y + round(court.table_y - court.net_top_y)
                cv2.line(image, (x, y), (x, base), color, unit, cv2.LINE_AA)
            cv2.circle(image, (x, y), 2*unit, color, -1, cv2.LINE_AA)


def _draw_player(image, pose, number, label, scale, locked=False):
    from .metrics import elbow_angle

    _skeleton(image, pose)
    h, w = image.shape[:2]
    visible = [(round(p.x*w), round(p.y*h)) for p in pose.landmarks
               if p.visibility >= .5 and 0 <= p.x <= 1 and 0 <= p.y <= 1]
    if not visible:
        return
    x, y, a, b = cv2.boundingRect(np.array(visible, np.int32))
    color = ((93, 243, 204), (252, 200, 95), (160, 148, 255))[(number-1) % 3]
    cv2.rectangle(image, (x-7, y-7), (x+a+7, y+b+7), color, 1)
    text = f"P{number}" + (" LOCK" if locked else "")
    if label:
        n, stroke = label
        phase = next((key for key, (lo, hi) in stroke.phases.items()
                      if lo <= pose.frame_index <= hi), "")
        text += f" #{n} {stroke.label} {phase}"
        angle = elbow_angle(pose, stroke.active_side or "right")
        if math.isfinite(angle):
            text += f" {angle:.0f}deg"
    font = cv2.FONT_HERSHEY_SIMPLEX
    size = cv2.getTextSize(text, font, scale*.72, 1)[0]
    left, base = max(2, min(x-7, w-size[0]-10)), max(round(84*scale), y-12)
    cv2.rectangle(image, (left, base-size[1]-6), (left+size[0]+7, base+5), (49, 33, 24), -1)
    cv2.putText(image, text, (left+3, base), font, scale*.72, color, 1, cv2.LINE_AA)


def _draw_ball(image, points, events, i, scale):
    previous = None
    for j in range(i-11, i+1):
        point = points.get(j)
        if not point:
            previous = None
            continue
        xy = round(point.x), round(point.y)
        if previous:
            cv2.line(image, previous, xy, (40+16*(i-j), 220, 255-15*(i-j)), 2, cv2.LINE_AA)
        if j == i:
            cv2.circle(image, xy, 9, (130, 130, 130) if point.predicted else (20, 240, 255), 2)
        if j in events and i-j < 5:
            cv2.circle(image, xy, 13, (60, 115, 255), 2)
            cv2.putText(image, events[j], (xy[0]-20, xy[1]-20), cv2.FONT_HERSHEY_SIMPLEX,
                        scale*.8, (75, 224, 255), 2, cv2.LINE_AA)
        previous = xy


def write_annotated_video(input_path, output_path, sequence, strokes, *,
                          sequences=None, strokes_by_player=None, ball=None, use_pipeline=True,
                          court=None, locked_players=()) -> Path:
    path = Path(output_path)
    if path.resolve() == Path(input_path).resolve():
        raise ValueError("标注视频不能覆盖输入视频")
    sequences = sequences or {1: sequence}
    labels = {(key, i): (n, s) for key, items in (strokes_by_player or {1: strokes}).items()
              for n, s in enumerate(items, 1) for i in range(s.start_frame, s.end_frame + 1)}
    points, events = {}, {}
    if ball:
        points = {p.frame_index: p for p in ball.points}
        events.update({e["frame"]: "NET" for e in ball.crossings})
        events.update({j: "BOUNCE" for j in ball.bounces})
        events.update({j: f"HIT P{k}" for j, k in ball.contacts.items()})
    w, h = sequence.width, sequence.height
    scale = min(w / 1050, h / 480)
    with _writer(path, sequence.fps, w, h) as writer:
        count = 0
        def draw(item):
            i, t, image = item
            if i >= len(sequence.frames) or image.shape[:2] != (h, w):
                raise RuntimeError("视频与姿态序列不匹配")
            text = f"MTT   {t:05.2f}s"
            if ball and ball.speed_m_s is not None:
                text += f"     ~{ball.speed_m_s:.1f} m/s    {ball.spin}"
            if not any(seq.frames[i].landmarks for seq in sequences.values()):
                text += "   NO POSE"
            cv2.rectangle(image, (0, 0), (w, round(55 * scale)), (50, 40, 25), -1)
            cv2.putText(image, text, (10, round(38 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, (240, 255, 243), max(1, round(scale * 2)), cv2.LINE_AA)
            draw_court(image, court)
            for key, seq in sequences.items():
                _draw_player(image, seq.frames[i], key, labels.get((key, i)), scale,
                             key in locked_players)
            _draw_ball(image, points, events, i, scale)
            return image

        def encode(image):
            nonlocal count
            writer.write(image)
            count += 1

        run_pipeline(read_video(input_path), draw, encode, use_pipeline)
        if count != len(sequence.frames):
            raise RuntimeError("视频帧数与姿态序列不一致")
    return path


def make_web_preview(source, target):
    """为不支持 MPEG-4 Part 2 的浏览器生成等比例 VP8 预览。"""
    fps = video_fps(source)
    frames = read_video(source)
    _, _, first = next(frames)
    h, w = first.shape[:2]
    ratio = min(1, 800 / max(w, h))
    size = tuple(2 * int(x * ratio / 2) for x in (w, h))
    with _writer(Path(target), fps, *size, "VP80") as writer:
        writer.write(cv2.resize(first, size))
        for _, _, frame in frames:
            writer.write(cv2.resize(frame, size))
    return Path(target)
