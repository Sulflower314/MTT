"""对各姿态坐标应用 One Euro 自适应低通滤波。"""

from dataclasses import replace
from math import isfinite, tau

from .models import PoseSequence


class _OneEuro:
    def __init__(self, value):
        self.raw = self.value = value
        self.derivative = 0.0

    def update(self, value, dt, min_cutoff, beta, d_cutoff):
        rate = (value - self.raw) / dt
        self.raw = value
        self.derivative += (rate - self.derivative) / (1 + 1 / (tau * d_cutoff * dt))
        cutoff = min_cutoff + beta * abs(self.derivative)
        self.value += (value - self.value) / (1 + 1 / (tau * cutoff * dt))
        return self.value


def smooth_sequence(sequence: PoseSequence, *, min_cutoff=1.0, beta=4.0,
                    d_cutoff=1.0) -> PoseSequence:
    """保留帧号、时间戳和可见度，遇到缺测后从下一次观测重新开始。"""
    if (not all(map(isfinite, (min_cutoff, beta, d_cutoff)))
            or min_cutoff <= 0 or d_cutoff <= 0 or beta < 0):
        raise ValueError("截止频率必须为正数，速度系数必须为非负数")

    frames = []
    filters = {}
    previous = None
    max_gap = max(.15, 3 / sequence.fps) if sequence.fps > 0 else .15
    for frame in sequence.frames:
        dt = frame.timestamp - previous.timestamp if previous is not None else 0
        if previous is None or frame.frame_index != previous.frame_index + 1 or not 0 < dt <= max_gap:
            filters.clear()
        current = {}
        landmarks = []
        for i, point in enumerate(frame.landmarks):
            visibility = point.visibility if isfinite(point.visibility) else 0.0
            if visibility < .5 or not (isfinite(point.x) and isfinite(point.y)):
                landmarks.append(replace(point, visibility=visibility))
                continue
            coordinates = []
            for axis, value in enumerate((point.x, point.y, point.z)):
                if isfinite(value):
                    key = i, axis
                    state = filters.get(key)
                    if state is None:
                        state = _OneEuro(value)
                    else:
                        value = state.update(value, dt, min_cutoff, beta, d_cutoff)
                    current[key] = state
                coordinates.append(value)
            landmarks.append(replace(point, x=coordinates[0], y=coordinates[1], z=coordinates[2]))
        frames.append(replace(frame, landmarks=landmarks))
        filters = current
        previous = frame
    return replace(sequence, frames=frames)
