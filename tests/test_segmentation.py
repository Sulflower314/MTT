import math

from mtt.models import PoseSequence
from mtt.pipeline import _synthetic_sequence
from mtt.segmentation import SegmentationConfig, segment_strokes


def test_peak_order_and_phases():
    strokes = segment_strokes(_synthetic_sequence())
    assert [s.label for s in strokes] == ["forehand", "backhand", "forehand"]
    assert all(s.active_side == "right" for s in strokes)
    for s, expected in zip(strokes, (15, 45, 75)):
        assert abs(s.impact_frame - expected) <= 1
        assert s.start_frame < s.impact_frame < s.end_frame
        covered = [i for a, b in s.phases.values() for i in range(a, b+1)]
        assert covered == list(range(s.start_frame, s.end_frame + 1))
    assert all(a.end_frame < b.start_frame for a, b in zip(strokes, strokes[1:]))
    assert strokes[1].impact_frame - strokes[1].start_frame > strokes[2].impact_frame - strokes[2].start_frame


def test_left_handed_mirror():
    seq = _synthetic_sequence(60)
    for f in seq.frames:
        for a, b in ((11, 12), (13, 14), (15, 16)):
            f.landmarks[a], f.landmarks[b] = f.landmarks[b], f.landmarks[a]
        for p in f.landmarks:
            p.x = 1 - p.x
    strokes = segment_strokes(seq)
    assert [s.label for s in strokes] == ["forehand", "backhand"]
    assert all(s.active_side == "left" for s in strokes)


def test_other_and_custom_classifier():
    seq = _synthetic_sequence(30)
    for i, f in enumerate(seq.frames):
        f.landmarks[16].x = .6
        f.landmarks[16].y = .45 + .15 * math.tanh((i-15) / 3)
    assert segment_strokes(seq)[0].label == "other"

    class Constant:
        def classify(self, sequence, stroke):
            return "backhand"

    assert segment_strokes(seq, SegmentationConfig(classifier=Constant()))[0].label == "backhand"


def test_static_and_occluded():
    assert not segment_strokes(PoseSequence([]))
    seq = _synthetic_sequence(30)
    assert not segment_strokes(PoseSequence([seq.frames[0]] * 30))
    for frame in seq.frames[7:24]:
        frame.landmarks = []
    assert not segment_strokes(seq)
