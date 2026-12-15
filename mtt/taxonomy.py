"""以台面、姿态和片内球路估计单拍技术。"""

from bisect import bisect_left, bisect_right
from math import atan2, degrees, hypot, isfinite
from statistics import median

from .ball import estimate_spin
from .comparison import technique_advice
from .models import TECHNIQUES, BallTrack, CourtGeometry, PoseSequence, Stroke, StrokeMetrics
from .segmentation import active_side, classify_stroke


def _geometry(sequence, impact_frame, court):
    frame = sequence.frames[impact_frame] if 0 <= impact_frame < len(sequence.frames) else None
    width = sequence.width or (frame.width if frame else 0) or (court.width if court else 0)
    height = sequence.height or (frame.height if frame else 0) or (court.height if court else 0)
    return width, height


def _motion(sequence, stroke, side, metric, aspect, fps):
    start, impact, end = stroke.start_frame, stroke.impact_frame, stroke.end_frame
    features = {}
    if not 0 <= start <= impact <= end < len(sequence.frames):
        return features, None, None

    frames = sequence.frames
    wrists, angles, heights, sizes = {}, {}, {}, []
    for index in range(start, end + 1):
        frame = frames[index]
        shoulder, hip, wrist, elbow = (frame.point(f"{side}_{name}")
                                      for name in ("shoulder", "hip", "wrist", "elbow"))
        hand = frame.point(f"{side}_index") or frame.point(f"{side}_pinky")
        if shoulder and hip and abs(hip.y - shoulder.y) >= .02:
            sizes.append(abs(hip.y - shoulder.y))
        if wrist:
            wrists[index] = wrist
            if shoulder:
                heights[index] = shoulder.y - wrist.y
        if wrist and elbow and hand:
            arm = ((wrist.x - elbow.x) * aspect, wrist.y - elbow.y)
            fingers = ((hand.x - wrist.x) * aspect, hand.y - wrist.y)
            if min(hypot(*arm), hypot(*fingers)) > 1e-6:
                cross = arm[0] * fingers[1] - arm[1] * fingers[0]
                dot = arm[0] * fingers[0] + arm[1] * fingers[1]
                angles[index] = degrees(atan2(cross, dot))

    scale = median(sizes) if sizes else .24
    features["pose_coverage"] = len(wrists) / (end - start + 1)
    features["torso_height"] = scale if sizes else None
    back_first, back_last = stroke.phases.get("backswing", (start, impact - 1))
    back_first, back_last = max(start, back_first), min(impact - 1, back_last)
    prepare = range(back_first, min(back_last + 1, back_first + max(1, round(fps * .08))))
    if (back_heights := [heights[i] for i in prepare if i in heights]):
        features["backswing_height"] = median(back_heights) / scale
    if impact in heights:
        features["impact_height"] = heights[impact] / scale

    follow = min(end, impact + max(1, round(fps * .10)))
    samples = [i for i in range(start, follow + 1) if i in wrists]
    if (len(samples) >= 3 and len(samples) >= .7 * (follow - start + 1)
            and samples[0] < impact <= samples[-1]):
        first, last = wrists[samples[0]], wrists[samples[-1]]
        dx, rise = abs(last.x - first.x) * aspect / scale, (first.y - last.y) / scale
        travel = hypot(dx, rise)
        features["swing_travel"] = travel
        if travel >= .08:
            features["swing_elevation_deg"] = degrees(atan2(rise, dx))

    speeds = {}
    for i in range(start + 1, end + 1):
        if i - 1 in wrists and i in wrists:
            prev, point = wrists[i - 1], wrists[i]
            dt = frames[i].timestamp - frames[i - 1].timestamp
            dt = dt if isfinite(dt) and dt > 0 else 1 / fps
            speeds[i] = hypot((point.x - prev.x) * aspect, point.y - prev.y) / (dt * scale)
    near = max(1, round(fps * .08))
    if (contact := [v for i, v in speeds.items() if abs(i - impact) <= near]):
        features["wrist_contact_speed"] = max(contact)
        features["wrist_peak_speed"] = max(speeds.values())
        if (before := [v for i, v in speeds.items() if i < impact - near]):
            features["wrist_speed_gain"] = max(contact) - median(before)
    elif metric and metric.wrist_peak_speed is not None and isfinite(metric.wrist_peak_speed):
        features["wrist_peak_speed"] = metric.wrist_peak_speed / scale

    release = max(1, round(fps * .16))
    if (warmup := [v for i, v in angles.items() if impact - release <= i < impact]):
        if (through := [v for i, v in angles.items() if impact <= i <= follow]):
            features["wrist_flexion_change_deg"] = max(
                abs((b - a + 180) % 360 - 180) for a in warmup for b in through)
    if metric and metric.wrist_angle is not None and isfinite(metric.wrist_angle):
        features["wrist_angle_deg"] = float(metric.wrist_angle)
    return features, wrists.get(impact), scale


def _table_position(court, ball, contact, scale, width, height):
    if contact is None or not (width > 0 and height > 0):
        return None, "unknown"
    calibration = ball.calibration if ball else {}
    table_y = court.table_y if court and court.table_y is not None else calibration.get("table_y")
    offset = ((table_y - contact[1]) / (height * scale)
              if table_y is not None and isfinite(table_y) else None)
    if court and (court.source != "fallback" or court.confidence >= .35):
        if court.table_polygon:
            xs, ys = zip(*court.table_polygon)
            bounds = min(xs), min(ys), max(xs), max(ys)
        else:
            bounds = court.table_bbox
        if bounds:
            x, y = contact
            left, top, right, bottom = bounds
            # 端视机位用台面的纵深投影约束台内位置。
            if court.orientation == "end" and left <= x <= right and court.table_polygon:
                section = []
                polygon = court.table_polygon
                for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
                    if x1 != x2 and min(x1, x2) <= x <= max(x1, x2):
                        section.append(y1 + (y2 - y1) * (x - x1) / (x2 - x1))
                if len(section) >= 2:
                    top, bottom = min(section), max(section)
            if court.orientation == "end":
                inside = left <= x <= right and top - .16 * height * scale <= y <= bottom + .06 * height * scale
            else:
                inside = left <= x <= right and y <= bottom + .12 * height * scale
            return offset, "inside" if inside else "outside"
    return offset, "unknown"


def _ball_features(ball, points, events, impact, fps, pixel_scale, serve_candidate):
    features = {"spin": "unknown"}
    if serve_candidate:
        incoming = []
        last = impact - 1 if impact - 1 in points else impact - 2
        for i in range(last, impact - round(.7 * fps) - 1, -1):
            if i not in points:
                break
            incoming.append(points[i])
        if len(incoming) >= 3 and len(incoming) - 1 >= .10 * fps:
            horizontal = max(p.x for p in incoming) - min(p.x for p in incoming)
            top = min(p.y for p in incoming)
            rise, descent = incoming[-1].y - top, incoming[0].y - top
            if rise >= .18 * pixel_scale and descent >= .06 * pixel_scale and horizontal <= rise * .85:
                features["serve_setup"] = "ball_toss"
            elif hypot(horizontal, max(p.y for p in incoming) - top) <= .07 * pixel_scale:
                features["serve_setup"] = "stationary_ball"

    flight = []
    next_event = bisect_right(events, impact)
    end = impact + max(6, round(.45 * fps))
    if next_event < len(events):
        end = min(end, events[next_event])
    first_point = impact if impact in points else impact + 1
    for i in range(first_point, end):
        if i not in points:
            break
        flight.append(points[i])
    if len(flight) >= 3:
        features["outgoing_ball_rise"] = (flight[0].y - min(p.y for p in flight)) / pixel_scale
    length = ball.calibration.get("length_px")
    if len(flight) >= 6 and length is not None and isfinite(length) and length > 0:
        local = BallTrack(points=flight, calibration={"length_px": length})
        features["spin"], _ = estimate_spin(local, fps)
        if features["spin"] != "unknown":
            features["spin_source"] = "outgoing_ball"
    return features


def _stationary_setup(sequence, stroke, side, aspect, scale, fps):
    # 缺球时要求两手相近及持续静止，避免把片段开头的普通回球当作发球。
    count = max(3, round(fps * .18))
    if stroke.start_frame < count or stroke.start_frame >= len(sequence.frames):
        return False
    other = "left" if side == "right" else "right"
    positions = []
    for frame in sequence.frames[stroke.start_frame - count:stroke.start_frame]:
        wrist, free = frame.point(f"{side}_wrist"), frame.point(f"{other}_wrist")
        if wrist is None or free is None or hypot((wrist.x - free.x) * aspect, wrist.y - free.y) > .65 * scale:
            return False
        positions.append((wrist.x * aspect, wrist.y))
    x, y = positions[0]
    return max(hypot(a - x, b - y) for a, b in positions) <= .08 * scale


def _decide(hand, features):
    f = features
    zone, spin = f["table_zone"], f["spin"]
    angle, travel = f.get("swing_elevation_deg"), f.get("swing_travel", 0.)
    speed = f.get("wrist_contact_speed", f.get("wrist_peak_speed", 0.))
    gain, flexion = f.get("wrist_speed_gain", 0.), f.get("wrist_flexion_change_deg", 0.)
    high, back = f.get("impact_height", -1.), f.get("backswing_height", -1.)
    table_height = f.get("impact_height_above_table")
    known_hand = hand in {"forehand", "backhand"}
    setup = f.get("serve_setup")
    if known_hand and setup and (angle is not None or setup == "ball_toss"):
        evidence = {"ball_toss": "首拍前球明显抛起并回落", "stationary_ball": "首拍前实测球持续静止",
                    "stationary_pose": "首拍前双手靠近且持拍手静止"}
        return f"{hand}_serve", .59 if setup == "stationary_pose" else .83, evidence[setup]
    if angle is None:
        return "unknown", 0., "有效腕部轨迹不足"

    compact = travel <= .62
    snap = flexion >= 24 and (gain >= 1.0 or speed >= 4.2)
    if zone == "outside" and angle >= 48 and travel >= .64 and (
            f.get("outgoing_ball_rise", 0.) >= .45 or (angle >= 60 and speed <= 4.8)):
        return "lob", .77, "台外向上托送，挥拍仰角大"
    if zone != "inside" and angle <= -30 and travel >= .60 and (
            spin == "backspin" or (back >= -.55 and angle <= -40)):
        return "chop", .77, "较高引拍后作长幅向前下挥"
    if known_hand and zone == "inside" and compact and (
            (angle <= -15 and speed < 3.8) or (spin == "backspin" and angle < 5 and speed < 4.6)):
        return f"{hand}_push", .79, "台内短幅向前下挥，触球腕速较低"
    if known_hand and zone == "inside" and compact and angle >= 12 and (
            (hand == "forehand" and speed >= 2.3) or (hand == "backhand" and (snap or spin == "sidespin"))):
        reason = "台内短幅向前上方挑击" if hand == "forehand" else "台内短幅上挥并伴随手腕屈伸或侧旋"
        return f"{hand}_flick", .81, reason
    if hand == "forehand" and speed >= 4.5 and angle <= 12 and (
            high >= -.12 or (table_height is not None and table_height >= .7 and back >= -.30)):
        return "forehand_smash", .81, "高点触球，持拍手快速向前或向下加速"
    if hand == "backhand" and compact and snap and -30 <= angle < 22 and speed >= 3.2:
        return "backhand_smash", .79, "反手短促挥拍，触球附近腕部屈伸并加速"
    if known_hand and travel >= .35 and angle >= 18 and spin == "topspin":
        return f"{hand}_loop", .82, "向前上方挥拍，实测出球呈上旋趋势"
    if known_hand and travel >= .52 and angle >= 28 and (back <= -.28 or angle >= 42):
        return f"{hand}_loop", .74, "从较低位置作较长的向前上方挥拍"
    if travel <= .38 and -23 <= angle <= 23 and speed <= 3.0 and flexion < 24:
        return "block", .66, "引拍与随挥短，腕部较稳定"
    if known_hand and -35 <= angle <= 42:
        return f"{hand}_drive", .65, "以向前挥拍为主，合并正反手粗类"
    return "other", .30, "已观察到挥拍，细类证据有限"


def classify_strokes(
    sequence: PoseSequence, strokes: list[Stroke], metrics: list[StrokeMetrics],
    *, court: CourtGeometry | None = None, ball: BallTrack | None = None,
    first_impact: int | None = None,
) -> None:
    """原地写入单拍细类。所有输入帧号均为片内帧号。"""
    fps = sequence.fps if isfinite(sequence.fps) and sequence.fps > 0 else 30.
    points = {p.frame_index: p for p in ball.points if not p.predicted and isfinite(p.x) and isfinite(p.y)} if ball else {}
    real_frames = sorted(points)
    bounces_and_contacts = (set(ball.bounces) | ball.contacts.keys()) if ball else set()
    earliest_ball_event = min(bounces_and_contacts, default=None)
    events = sorted(bounces_and_contacts | set(ball.turns)) if ball else []
    fallback_side = active_side(sequence) if any(s.active_side not in {"right", "left"} for s in strokes) else ""
    for index, stroke in enumerate(strokes):
        side = stroke.active_side if stroke.active_side in {"right", "left"} else fallback_side
        start, impact, end = stroke.start_frame, stroke.impact_frame, stroke.end_frame
        width, height = _geometry(sequence, impact, court)
        aspect = width / height if width > 0 and height > 0 else 1.
        metric = metrics[index] if metrics is not None and index < len(metrics) else None
        motion, wrist, scale = _motion(sequence, stroke, side, metric, aspect, fps)
        scale = scale or .24
        pixel_scale = max(1., scale * height)
        first = first_impact == impact
        serve_candidate = first and (earliest_ball_event is None or earliest_ball_event >= impact)
        ball_point = points.get(impact)
        if ball_point and wrist and height > 0 and width > 0:
            if hypot(ball_point.x - wrist.x * width, ball_point.y - wrist.y * height) > .65 * pixel_scale:
                ball_point = None
        contact = (ball_point.x, ball_point.y) if ball_point else None
        if wrist and ball_point is None:
            contact = (wrist.x * width, wrist.y * height)
        table_height, zone = _table_position(court, ball, contact, scale, width, height)
        features = {
            **motion, "table_zone": zone, "impact_height_above_table": table_height,
            "contact_position_source": "ball" if ball_point else "wrist" if wrist else "unknown",
            "first_impact": first, "spin": "unknown",
        }
        if metric is not None:
            for name in ("elbow_angle_impact", "elbow_angle_range", "shoulder_hip_twist",
                         "backswing_to_impact_seconds"):
                value = getattr(metric, name)
                if value is not None and isfinite(value):
                    features[name] = float(value)
        ball_near_wrist = impact not in points or ball_point is not None
        if points and height > 0 and ball_near_wrist:
            features.update(_ball_features(ball, points, events, impact, fps, pixel_scale, serve_candidate))
        precontact = bisect_left(real_frames, impact) - bisect_left(real_frames, max(0, impact - round(fps * .7)))
        if (serve_candidate and precontact == 0 and ball_near_wrist and zone != "inside"
                and _stationary_setup(sequence, stroke, side, aspect, scale, fps)):
            features["serve_setup"] = "stationary_pose"

        hand = stroke.label
        if hand not in {"forehand", "backhand"} and 0 <= start <= impact <= end < len(sequence.frames):
            hand = classify_stroke(sequence, stroke)
        code, confidence, evidence = _decide(hand, features)
        if code not in {"unknown", "other"} and not ball_point and "serve_setup" not in features:
            confidence = max(0., confidence - .08)
        stroke.technique = code
        stroke.technique_zh = TECHNIQUES[code]
        stroke.technique_confidence = round(confidence, 2)
        stroke.technique_source = "local_rules"
        stroke.technique_evidence = evidence
        stroke.technique_features = features
        stroke.technique_advice = technique_advice(code)


__all__ = ["classify_strokes"]
