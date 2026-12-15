"""流式视频读写、骨架和阶段标注。"""

import math
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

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


def make_synthetic_video(path, sequence: PoseSequence) -> Path:
    path = Path(path)
    if not sequence.frames:
        raise RuntimeError("合成视频需要至少一帧")
    w, h = sequence.width, sequence.height
    with _writer(path, sequence.fps, w, h) as writer:
        for pose in sequence.frames:
            image = np.full((h, w, 3), (247, 244, 236), np.uint8)
            image[int(h * .92):] = (201, 219, 209)
            _skeleton(image, pose, synthetic=True)
            writer.write(image)
    return path


def write_annotated_video(input_path, output_path, sequence, strokes) -> Path:
    from .metrics import elbow_angle

    path = Path(output_path)
    if path.resolve() == Path(input_path).resolve():
        raise ValueError("标注视频不能覆盖输入视频")
    labels = {i: (n, s) for n, s in enumerate(strokes, 1)
              for i in range(s.start_frame, s.end_frame + 1)}
    w, h = sequence.width, sequence.height
    with _writer(path, sequence.fps, w, h) as writer:
        count = 0
        for i, t, image in read_video(input_path):
            if i >= len(sequence.frames) or image.shape[:2] != (h, w):
                raise RuntimeError("视频与姿态序列不匹配")
            pose = sequence.frames[i]
            _skeleton(image, pose)
            text = f"{t:05.2f}s"
            if i in labels:
                n, stroke = labels[i]
                phase = next((key for key, (a, b) in stroke.phases.items() if a <= i <= b), "")
                text += f"   #{n} {stroke.label.upper()}   {phase}"
                angle = elbow_angle(pose, stroke.active_side or "right")
                if math.isfinite(angle):
                    text += f"   Elbow {angle:.0f} deg"
            if not pose.landmarks:
                text += "   NO POSE"
            scale = min(w / 1050, h / 480)
            cv2.rectangle(image, (0, 0), (w, round(55 * scale)), (50, 40, 25), -1)
            cv2.putText(image, text, (10, round(38 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, (240, 255, 243), max(1, round(scale * 2)), cv2.LINE_AA)
            writer.write(image)
            count += 1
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
