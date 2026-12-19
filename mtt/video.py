"""流式视频读写、骨架和阶段标注。"""

import math
import os
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_MSMF", "0")
import subprocess
import time
import shutil
from bisect import bisect_right
from contextlib import contextmanager
from operator import attrgetter
from pathlib import Path

import cv2
import numpy as np

from .runtime import run_pipeline
from .models import FrameSpan, MEDIAPIPE_LANDMARK_NAMES, PoseSequence, VideoInfo


def _normalized_crop(crop_rect, width, height):
    """Normalize an original-frame crop rectangle when the model helper exists."""
    if crop_rect is None:
        return None
    try:
        from .models import normalize_crop_rect
    except ImportError:
        normalize_crop_rect = None
    if normalize_crop_rect is not None:
        return normalize_crop_rect(crop_rect, width, height)
    if len(crop_rect) != 4:
        raise ValueError("裁剪区域须为 x1,y1,x2,y2")
    x1, y1, x2, y2 = map(int, crop_rect)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("裁剪区域超出视频画面")
    if x2 - x1 < 64 or y2 - y1 < 64:
        raise ValueError("裁剪区域最小为 64×64")
    x2 -= (x2 - x1) % 2
    y2 -= (y2 - y1) % 2
    if x2 - x1 < 64 or y2 - y1 < 64:
        raise ValueError("裁剪区域对齐后小于 64×64")
    if x1 == 0 and y1 == 0 and x2 == width and y2 == height:
        return None
    return x1, y1, x2, y2


def _crop_image(image, crop_rect):
    if crop_rect is None:
        return image
    height, width = image.shape[:2]
    rect = _normalized_crop(crop_rect, width, height)
    if rect is None:
        return image
    x1, y1, x2, y2 = rect
    return np.ascontiguousarray(image[y1:y2, x1:x2])

_VIDEO_ENCODERS = {}
_NVENC_RUNTIME = None
_X264_RUNTIME = None


def video_encoder(path):
    """Return the encoder selected for a previously exported video."""
    return _VIDEO_ENCODERS.get(str(Path(path).resolve()))

BONES = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23),
         (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
         (27, 31), (28, 32))
STROKE_OVERLAYS = {
    "forehand_drive": "FH DRIVE", "forehand_loop": "FH LOOP",
    "forehand_flick": "FH FLICK", "forehand_smash": "FH SMASH",
    "forehand_push": "FH PUSH", "forehand_serve": "FH SERVE",
    "backhand_drive": "BH DRIVE", "backhand_loop": "BH LOOP",
    "backhand_flick": "BH FLICK", "backhand_smash": "BH SMASH",
    "backhand_push": "BH PUSH", "backhand_serve": "BH SERVE",
    "chop": "CHOP", "block": "BLOCK", "lob": "LOB",
}


@contextmanager
def _capture(path):
    if not Path(path).is_file():
        raise RuntimeError(f"找不到视频：{path}")
    try:
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    except (TypeError, AttributeError):
        cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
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


def _video_info(cap):
    fps = _fps(cap)
    values = [cap.get(prop) for prop in (cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FRAME_WIDTH,
                                        cv2.CAP_PROP_FRAME_HEIGHT)]
    if any(not math.isfinite(value) or value < 1 for value in values):
        raise RuntimeError("视频帧数或尺寸无效")
    return VideoInfo(fps, *map(int, values))


def probe_video(path) -> VideoInfo:
    """读取原片元数据，无需解码画面。"""
    with _capture(path) as cap:
        return _video_info(cap)


def _grab_frames(cap, count):
    return all(cap.grab() for _ in range(count))


def _seek_and_grab(cap, path, frame_index, fps):
    # 实拍长 GOP 的 seek 可能落在目标之后，按逐渐增大的窗口回退再校准。
    back_steps = (0.5, 2.0, 5.0, 12.0)
    tried = set()
    for seconds in back_steps:
        seek_frame = max(0, frame_index - max(1, round(fps * seconds)))
        if seek_frame in tried:
            continue
        tried.add(seek_frame)
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, seek_frame) or not cap.grab():
            continue
        raw_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
        pos = round(raw_pos)
        if abs(raw_pos - pos) >= 1e-3 or not 1 <= pos <= frame_index + 1:
            continue
        if _grab_frames(cap, frame_index + 1 - pos):
            return True
        if seek_frame == 0:
            break
    # 跳转不受支持时，优先保持 FFmpeg 后端重开，避免落回 MSMF。
    try:
        reopened = cap.open(str(path), cv2.CAP_FFMPEG)
    except (TypeError, AttributeError):
        reopened = cap.open(str(path))
    if not reopened:
        reopened = cap.open(str(path))
    return bool(reopened) and _grab_frames(cap, frame_index + 1)


def _read_frames(cap, path, fps, indices):
    next_frame = 0
    for index in indices:
        gap = index - next_frame
        if gap <= 2.5 * fps:
            ok = _grab_frames(cap, gap + 1)
        else:
            ok = _seek_and_grab(cap, path, index, fps)
        ok, image = cap.retrieve() if ok else (False, None)
        if not ok or image is None:
            raise RuntimeError(f"无法解码第 {index} 帧：{path}")
        yield index, index / fps, image
        next_frame = index + 1


def read_frame_at(path, frame_index=None, time_sec=None, *, crop_rect=None):
    """读取一帧 BGR 图。秒数定位到该时刻正在显示的帧。"""
    if frame_index is not None and time_sec is not None:
        raise ValueError("帧号和秒数只能指定一个")
    with _capture(path) as cap:
        info = _video_info(cap)
        if time_sec is not None:
            if not 0 <= time_sec < info.duration_sec:
                raise ValueError("时间超出视频范围")
            frame_index = math.floor(time_sec * info.fps + 1e-9)
            frame_index = min(frame_index, info.frame_count - 1)
        if frame_index is None:
            frame_index = 0
        if type(frame_index) is not int or not 0 <= frame_index < info.frame_count:
            raise ValueError("帧号超出视频范围")
        ok = _seek_and_grab(cap, path, frame_index, info.fps) if frame_index else cap.grab()
        ok, image = cap.retrieve() if ok else (False, None)
        if not ok or image is None:
            raise RuntimeError(f"无法解码第 {frame_index} 帧：{path}")
        return _crop_image(image, crop_rect)


def read_frames_at(path, frame_indices, *, crop_rect=None):
    """一次打开视频，按升序读取指定帧并返回帧号到 BGR 图像的映射。"""
    indices = sorted(set(frame_indices))
    if not indices:
        return {}
    if any(type(index) is not int for index in indices):
        raise ValueError("帧号必须是整数")
    with _capture(path) as cap:
        info = _video_info(cap)
        if any(index < 0 or index >= info.frame_count for index in indices):
            raise ValueError("帧号超出视频范围")
        return {index: _crop_image(image, crop_rect) for index, _, image in
                _read_frames(cap, path, info.fps, indices)}


def read_video_range(path, frame_span=None, end_frame=None, *, start_frame=None,
                     crop_rect=None):
    """按原片半开区间读帧，支持 FrameSpan 或起止帧号。"""
    if start_frame is not None:
        if frame_span is not None:
            raise ValueError("帧范围和起始帧只能指定一个")
        frame_span = start_frame
    if not isinstance(frame_span, FrameSpan):
        frame_span = FrameSpan(frame_span, end_frame)
    elif end_frame is not None:
        raise ValueError("已有帧范围时无需再指定结束帧")
    yield from read_video_spans(path, (frame_span,), crop_rect=crop_rect)


def sample_video(path, start_frame=None, end_frame=None, sample_fps=6.0, *, frame_span=None,
                 crop_rect=None):
    """按目标帧率均匀采样，保留原片帧号和秒数。"""
    if not 0 < sample_fps < math.inf:
        raise ValueError("采样帧率须为有限正数")
    if frame_span is not None and (start_frame is not None or end_frame is not None):
        raise ValueError("帧范围和起止帧只能指定一种")
    with _capture(path) as cap:
        info = _video_info(cap)
        if frame_span is None:
            start = 0 if start_frame is None else start_frame
            end = info.frame_count if end_frame is None else end_frame
            frame_span = FrameSpan(start, end)
        if frame_span.end_frame > info.frame_count:
            raise ValueError("帧范围超出视频")
        rate = min(sample_fps, info.fps)
        count = max(1, math.ceil(len(frame_span) * (rate / info.fps)))
        # 每个取样点单独换算，避免固定整数步长造成累计漂移。
        indices = (frame_span.start_frame + round(n / rate * info.fps) for n in range(count))
        for index, time_sec, image in _read_frames(
                cap, path, info.fps, (i for i in indices if i < frame_span.end_frame)):
            yield index, time_sec, _crop_image(image, crop_rect)


def read_video_spans(path, spans, *, crop_rect=None):
    """按顺序读原片选段，一次打开解码器，按间隔决定 grab 或 seek。"""
    spans = tuple(spans)
    if not spans:
        return
    if any(left.end_frame > right.start_frame for left, right in zip(spans, spans[1:])):
        raise ValueError("片段须按时间排序且不能重叠")
    with _capture(path) as cap:
        info = _video_info(cap)
        if spans[-1].end_frame > info.frame_count:
            raise ValueError("帧范围超出视频")
        indices = (i for span in spans for i in range(span.start_frame, span.end_frame))
        for index, time_sec, image in _read_frames(cap, path, info.fps, indices):
            yield index, time_sec, _crop_image(image, crop_rect)


def read_video(path, *, crop_rect=None):
    with _capture(path) as cap:
        fps = _fps(cap)
        index = 0
        while True:
            ok, image = cap.read()
            if not ok:
                if not index:
                    raise RuntimeError(f"视频没有可解码帧：{path}")
                break
            yield index, index / fps, _crop_image(image, crop_rect)
            index += 1


class _FFmpegWriter:
    def __init__(self, path, fps, width, height, encoder):
        from .gpu_monitor import find_ffmpeg

        executable = find_ffmpeg()
        if not executable:
            raise RuntimeError("FFmpeg not found")
        codec = "h264_nvenc" if encoder == "h264_nvenc" else "libx264"
        command = [executable, "-hide_banner", "-loglevel", "error", "-y",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
                   "-r", str(fps), "-i", "-", "-an", "-c:v", codec]
        if codec == "h264_nvenc":
            command.extend(("-preset", "p4"))
        else:
            command.extend(("-preset", "medium", "-crf", "18"))
        command.extend(("-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)))
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.encoder = encoder

    def write(self, image):
        if image is None or image.ndim != 3:
            raise ValueError("图像必须是 BGR 三通道数组")
        try:
            self.process.stdin.write(image.tobytes())
        except (BrokenPipeError, OSError) as exc:
            detail = b""
            if self.process.stderr:
                try:
                    detail = self.process.stderr.read()
                except OSError:
                    pass
            raise RuntimeError(f"FFmpeg 编码失败：{detail.decode(errors='replace').strip()}") from exc

    def release(self):
        if self.process.poll() is not None:
            return
        try:
            self.process.stdin.close()
        except (OSError, ValueError):
            pass
        return_code = self.process.wait(timeout=30)
        if return_code:
            detail = self.process.stderr.read().decode(errors="replace").strip() \
                if self.process.stderr else ""
            raise RuntimeError(f"FFmpeg 编码失败：{detail}")


def _encoder_candidates(preference):
    from .gpu_monitor import find_ffmpeg, nvenc_available

    ffmpeg = find_ffmpeg()
    if preference == "opencv":
        return ("opencv",)
    if preference == "h264_nvenc":
        if not ffmpeg:
            return ("opencv",)
        if _probe_nvenc(ffmpeg):
            return ("h264_nvenc", "libx264", "opencv")
        return ("libx264", "opencv") if _probe_x264(ffmpeg) else ("opencv",)
    if preference == "libx264":
        return ("libx264", "opencv") if ffmpeg and _probe_x264(ffmpeg) else ("opencv",)
    if ffmpeg and nvenc_available() and _probe_nvenc(ffmpeg):
        return ("h264_nvenc", "libx264", "opencv")
    if ffmpeg and _probe_x264(ffmpeg):
        return ("libx264", "opencv")
    return ("opencv",)


def _probe_nvenc(ffmpeg):
    """Check the runtime driver once so an advertised encoder can fail over."""
    global _NVENC_RUNTIME
    if _NVENC_RUNTIME is not None:
        return _NVENC_RUNTIME
    try:
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
             "-i", "color=c=black:s=16x16:r=1", "-frames:v", "1",
             "-c:v", "h264_nvenc", "-f", "null", "-"],
            capture_output=True, timeout=8, check=False)
        _NVENC_RUNTIME = result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        _NVENC_RUNTIME = False
    return _NVENC_RUNTIME


def _probe_x264(ffmpeg):
    global _X264_RUNTIME
    if _X264_RUNTIME is not None:
        return _X264_RUNTIME
    try:
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
             "-i", "color=c=black:s=16x16:r=1", "-frames:v", "1",
             "-c:v", "libx264", "-f", "null", "-"],
            capture_output=True, timeout=8, check=False)
        _X264_RUNTIME = result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        _X264_RUNTIME = False
    return _X264_RUNTIME


@contextmanager
def _writer(path, fps, width, height, codec="mp4v", *, encoder_preference="auto",
            progress_callback=None, total_frames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if min(width, height) < 2 or fps <= 0:
        raise RuntimeError("视频尺寸或帧率无效")
    writer = None
    encoder = None
    for candidate in _encoder_candidates(encoder_preference):
        try:
            if candidate in ("h264_nvenc", "libx264"):
                writer = _FFmpegWriter(path, fps, width, height, candidate)
            else:
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps,
                                         (width, height))
                if not writer.isOpened():
                    writer.release()
                    writer = None
                    continue
            encoder = candidate
            break
        except (OSError, RuntimeError, ValueError):
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass
                writer = None
    if writer is None:
        raise RuntimeError(f"无法创建视频：{path}")
    _VIDEO_ENCODERS[str(path.resolve())] = encoder
    started = time.perf_counter()
    count = 0
    class WriterProxy:
        def write(self, image):
            nonlocal count, writer, encoder
            try:
                writer.write(image)
            except (OSError, RuntimeError):
                # FFmpeg can advertise an encoder while the Windows process
                # cannot open this output location.  Restart with the OpenCV
                # fallback and keep the current frame so the export remains
                # usable.
                if encoder == "opencv":
                    raise
                try:
                    writer.release()
                except Exception:
                    pass
                fallback = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec),
                                           fps, (width, height))
                if not fallback.isOpened():
                    fallback.release()
                    raise
                writer, encoder = fallback, "opencv"
                _VIDEO_ENCODERS[str(path.resolve())] = encoder
                writer.write(image)
            count += 1
            if progress_callback is not None and total_frames:
                from .models import ProgressUpdate
                elapsed = max(time.perf_counter() - started, 1e-9)
                rate = count / elapsed
                done = min(100.0, 100.0 * count / total_frames)
                eta = max(0.0, (total_frames - count) / rate) if rate else None
                progress_callback(ProgressUpdate(done, "标注视频导出编码",
                                                  f"已编码 {count} / {total_frames} 帧",
                                                  count, total_frames, rate, eta))

        def release(self):
            writer.release()

    try:
        yield WriterProxy()
    finally:
        writer.release()
        if not path.is_file():
            raise RuntimeError(f"导出视频不存在：{path}")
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
    net_polygon = getattr(court, "net_polygon", ())
    if len(net_polygon) == 4:
        net_quad = np.rint(net_polygon).astype(np.int32)
        overlay = image.copy()
        cv2.fillPoly(overlay, [net_quad], (235, 125, 55))
        cv2.addWeighted(overlay, .22, image, .78, 0, image)
        cv2.polylines(image, [net_quad], True, (235, 125, 55), unit, cv2.LINE_AA)
        cv2.line(image, tuple(net_quad[0]), tuple(net_quad[1]), (255, 235, 150), unit + 1,
                 cv2.LINE_AA)
    if len(court.net_posts) == 2:
        a, b = np.rint(court.net_posts).astype(np.int32)
        cv2.line(image, a, b, (85, 207, 255), unit+1, cv2.LINE_AA)
        for x, y in (a, b):
            if court.table_y is not None and court.net_top_y is not None:
                base = y + round(court.table_y - court.net_top_y)
                cv2.line(image, (x, y), (x, base), color, unit, cv2.LINE_AA)
            cv2.circle(image, (x, y), 2*unit, color, -1, cv2.LINE_AA)
    source = "API" if court.source == "api_vision" else "LOCAL"
    text = f"CAL {source}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(.3, min(image.shape[:2]) / 900)
    (width, height), _ = cv2.getTextSize(text, font, scale, unit)
    base = image.shape[0] - 5
    cv2.rectangle(image, (2, base-height-3), (width+8, base+3), (49, 33, 24), -1)
    cv2.putText(image, text, (5, base), font, scale, color, unit, cv2.LINE_AA)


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
        technique = STROKE_OVERLAYS.get(stroke.technique, stroke.label)
        text += f" #{n} {technique} {phase}"
        angle = elbow_angle(pose, stroke.active_side or "right")
        if math.isfinite(angle):
            text += f" {angle:.0f}deg"
    font = cv2.FONT_HERSHEY_SIMPLEX
    size = cv2.getTextSize(text, font, scale*.72, 1)[0]
    left, base = max(2, min(x-7, w-size[0]-10)), max(round(84*scale), y-12)
    cv2.rectangle(image, (left, base-size[1]-6), (left+size[0]+7, base+5), (49, 33, 24), -1)
    cv2.putText(image, text, (left+3, base), font, scale*.72, color, 1, cv2.LINE_AA)


def _draw_ball(image, points, events, i, scale, start_frame=0):
    previous = None
    for j in range(max(start_frame, i-11), i+1):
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


def _segment_at(segments, frame):
    index = bisect_right(segments, frame, key=attrgetter("start_frame")) - 1
    if index < 0:
        return None, 0
    segment = segments[index]
    if frame >= segment.end_frame:
        return None, segment.end_frame
    return segment, segment.start_frame


def _timecode(seconds):
    whole, milliseconds = divmod(round(seconds * 1000), 1000)
    minutes, seconds = divmod(whole, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def write_annotated_video(input_path, output_path, sequence, strokes, *,
                          sequences=None, strokes_by_player=None, ball=None, use_pipeline=True,
                          court=None, locked_players=(), timeline=None, export_mode="compact",
                          scenes=(), rallies=(), encoder_preference="auto",
                          progress_callback=None, crop_rect=None) -> Path:
    path = Path(output_path)
    if path.resolve() == Path(input_path).resolve():
        raise ValueError("标注视频不能覆盖输入视频")
    if export_mode not in ("compact", "full"):
        raise ValueError("导出模式仅支持 compact、full")
    sequences = sequences or {1: sequence}
    scenes, rallies = tuple(scenes), tuple(rallies)
    frames = read_video(input_path, crop_rect=crop_rect)
    w, h, fps = sequence.width, sequence.height, sequence.fps
    if crop_rect is not None:
        info = probe_video(input_path)
        normalized = _normalized_crop(crop_rect, info.width, info.height)
        if normalized is not None:
            x1, y1, x2, y2 = normalized
            w, h = x2 - x1, y2 - y1
    pose_count = output_count = len(sequence.frames)
    if timeline is not None:
        info = probe_video(input_path)
        w, h, fps = info.width, info.height, info.fps
        if crop_rect is not None:
            normalized = _normalized_crop(crop_rect, info.width, info.height)
            if normalized is not None:
                x1, y1, x2, y2 = normalized
                w, h = x2 - x1, y2 - y1
        pose_count = timeline.frame_count
        if timeline.spans and timeline.spans[-1].end_frame > info.frame_count:
            raise ValueError("导出帧范围超出视频")
        if export_mode == "compact":
            if not pose_count:
                raise ValueError("紧凑导出需要至少一帧")
            frames = read_video_spans(input_path, timeline.spans, crop_rect=crop_rect)
            output_count = pose_count
        else:
            output_count = info.frame_count
    if len(sequence.frames) != pose_count or any(len(seq.frames) != pose_count for seq in sequences.values()):
        raise RuntimeError("视频帧数与姿态序列不一致")

    labels = {(key, i): (n, s) for key, items in (strokes_by_player or {1: strokes}).items()
              for n, s in enumerate(items, 1) for i in range(s.start_frame, s.end_frame + 1)}
    points, events = {}, {}
    if ball:
        points = {p.frame_index: p for p in ball.points}
        events.update({e["frame"]: "NET" for e in ball.crossings})
        events.update({j: "BOUNCE" for j in ball.bounces})
        events.update({j: f"HIT P{k}" for j, k in ball.contacts.items()})
    scale = min(w / 1050, h / 480)
    with _writer(path, fps, w, h, encoder_preference=encoder_preference,
                 progress_callback=progress_callback, total_frames=output_count) as writer:
        count = 0

        def draw(item):
            i, t, image = item
            pose_index, span_start = i, 0
            if timeline is not None:
                local = timeline.original_to_local(i)
                if local is None:
                    pose_index = None
                else:
                    segment_index, local_frame = local
                    pose_index = timeline.offsets[segment_index] + local_frame
                    span_start = timeline.spans[segment_index].start_frame
            if image.shape[:2] != (h, w) or (pose_index is not None and pose_index >= pose_count):
                raise RuntimeError("视频与姿态序列不匹配")

            scene, scene_start = _segment_at(scenes, i)
            rally, rally_start = _segment_at(rallies, i)
            text = f"MTT   {_timecode(t)}" if timeline is not None else f"MTT   {t:05.2f}s"
            if scene is not None:
                text += f"   CAM {scene.scene_id}"
            if rally is not None:
                text += f"   RALLY {rally.rally_id}"
            if pose_index is not None:
                if ball and ball.speed_m_s is not None:
                    text += f"     ~{ball.speed_m_s:.1f} m/s    {ball.spin}"
                if not any(seq.frames[pose_index].landmarks for seq in sequences.values()):
                    text += "   NO POSE"
            cv2.rectangle(image, (0, 0), (w, round(55 * scale)), (50, 40, 25), -1)
            cv2.putText(image, text, (10, round(38 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, (240, 255, 243), max(1, round(scale * 2)), cv2.LINE_AA)
            if pose_index is not None:
                draw_court(image, scene.court if scene is not None else court)
                for key, seq in sequences.items():
                    _draw_player(image, seq.frames[pose_index], key, labels.get((key, i)), scale,
                                 key in locked_players)
                _draw_ball(image, points, events, i, scale, max(span_start, scene_start, rally_start))
            return image

        def encode(image):
            nonlocal count
            writer.write(image)
            count += 1

        run_pipeline(frames, draw, encode, use_pipeline)
        if count != output_count:
            raise RuntimeError("视频帧数与姿态序列不一致")
    if progress_callback is not None and output_count:
        from .models import ProgressUpdate
        progress_callback(ProgressUpdate(100.0, "标注视频导出编码", "标注视频编码完成",
                                         output_count, output_count, 0.0, 0.0))
    return path


def _is_h264_mp4(source):
    path = Path(source)
    if path.suffix.lower() != ".mp4":
        return False
    try:
        with _capture(path) as cap:
            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        code = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)).lower()
        return code in {"avc1", "h264", "x264", "encv"}
    except Exception:
        return False


def make_web_preview(source, target, *, crop_rect=None):
    """Return H.264 MP4 directly, otherwise generate a lightweight VP8 preview."""
    source = Path(source)
    if crop_rect is None and _is_h264_mp4(source):
        return source
    fps = video_fps(source)
    frames = read_video(source, crop_rect=crop_rect)
    _, _, first = next(frames)
    h, w = first.shape[:2]
    ratio = min(1, 800 / max(w, h))
    size = tuple(2 * int(x * ratio / 2) for x in (w, h))
    with _writer(Path(target), fps, *size, "VP80", encoder_preference="opencv") as writer:
        writer.write(cv2.resize(first, size))
        for _, _, frame in frames:
            writer.write(cv2.resize(frame, size))
    return Path(target)
