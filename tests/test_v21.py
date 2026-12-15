"""本地 V2.1 回归。GPU 用例仅使用现有权重或现场导出的微型测试模型。"""

import json
import sys
import threading
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from mtt import ComputeConfig, analyze_video, register_ball_detector, register_pose_backend
from mtt.__main__ import main
from mtt.ball import TrackNetBallDetector, YoloBallDetector
from mtt.pipeline import _demo_player, _synthetic_sequence
from mtt.pose import DEFAULT_GPU_MODEL, YoloPoseGPU, scheduled_analysis
from mtt.runtime import run_pipeline
from mtt.video import make_synthetic_video, read_video


@pytest.mark.parametrize("size", [0, 65, True, 1.5])
def test_batch_bounds(size):
    with pytest.raises(ValueError, match="batch_size"):
        ComputeConfig(batch_size=size)


def _tensor(rows):
    return SimpleNamespace(data=SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array(rows))))


def test_pose_batch_mapping_and_tail(workspace):
    path = workspace/"pose.pt"
    path.touch()
    image = np.zeros((100, 200, 3), np.uint8)
    poses = SimpleNamespace(keypoints=_tensor([[(10, 20, .75)]*17]*2))
    empty = SimpleNamespace(keypoints=None)
    with patch("mtt.pose.load_yolo") as load:
        model = load.return_value
        model.predict.side_effect = [[poses, empty], [poses]]
        with closing(YoloPoseGPU(path)) as backend:
            batch = backend.estimate_batch([image, image], [0, 33])
            assert batch[1] == [] and len(batch[0]) == 2
            pose = backend.estimate(image, 67)[0]
            assert pose.frame_index == 2 and pose.timestamp == .067
            assert len(pose.landmarks) == 33 and pose.point("left_index") is None
            assert pose.point("right_ankle").x == .05 and pose.point("left_wrist").y == .2
        assert model.predict.call_count == 2
        assert model.predict.call_args.kwargs == dict(device=0, half=True, max_det=4, verbose=False)


def _cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("无 CUDA")
    return torch


def test_cuda_pose_real_batch(workspace, monkeypatch):
    _cuda()
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(workspace))
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    yolo = pytest.importorskip("ultralytics")
    if not DEFAULT_GPU_MODEL.is_file():
        pytest.skip("未提供 YOLO 姿态权重")
    sample = Path(yolo.__file__).parent / "assets/bus.jpg"
    person = cv2.imread(str(sample)) if sample.is_file() else np.zeros((480, 640, 3), np.uint8)
    with closing(YoloPoseGPU()) as backend:
        pair = backend.estimate_batch([person, np.zeros_like(person)], [0, 40])
        assert backend.model.predictor.device.type == "cuda"
        assert backend.model.predictor.model.fp16 and backend.fp16_active
        assert len(pair) == 2 and not pair[1]
        if sample.is_file():
            assert pair[0] and len(pair[0][0].landmarks) == 33
            assert any(p.point("left_shoulder") for p in pair[0])


@pytest.mark.parametrize("stage", ["decode", "infer", "consume"])
def test_pipeline_cancels_full_queues(stage):
    closed = []

    def source():
        try:
            for n in range(10000):
                if stage == "decode" and n == 3:
                    raise RuntimeError(stage)
                yield n
        finally:
            closed.append(True)

    def action(name, n):
        if stage == name and n == 3:
            raise RuntimeError(stage)
        return n

    with pytest.raises(RuntimeError, match=stage):
        run_pipeline(source(), lambda n: action("infer", n), lambda n: action("consume", n))
    assert closed == [True]
    assert not any(t.name.startswith("mtt-") for t in threading.enumerate())


class Pair:
    def __init__(self):
        self.pairs = iter(zip(_demo_player(False).frames, _demo_player(True).frames))

    def estimate_batch(self, frames, times):
        return [list(next(self.pairs)) for _ in frames]

    def close(self):
        pass


def test_serial_equivalence_and_one_decode(workspace):
    register_pose_backend("v21pair", Pair)
    path = make_synthetic_video(workspace/"pair.mp4", _demo_player(False), _demo_player(True))
    reports = []
    for enabled in (False, True):
        with patch("mtt.pose.read_video", wraps=read_video) as decode:
            report = analyze_video(path, workspace/str(enabled), backend="v21pair", enable_reid=True,
                                   compute_config=ComputeConfig(use_pipeline=enabled))
            assert decode.call_count == 1
        info = report.metadata
        assert not info["fp16_active"] and info["pipeline_active"] == enabled
        assert info["pose_fps"] > 0 and info["batch_size"] == 16
        assert info["total_seconds"] >= info["analysis_seconds"] > 0
        assert report.ball.contacts and len(report.players) == 2
        reports.append(report)
    a, b = reports
    assert a.ball == b.ball and a.strokes == b.strokes
    assert [p.metrics for p in a.players] == [p.metrics for p in b.players]
    frames = [read_video(r.output_files["annotated_video"]) for r in reports]
    assert all(np.array_equal(x[2], y[2]) for x, y in zip(*frames, strict=True))


def test_registered_gpu_batch_and_failure_replay(workspace):
    register_pose_backend("v21pair", Pair)
    path = make_synthetic_video(workspace/"test.mp4", _synthetic_sequence(7))
    calls = []
    closed = []

    class Detector:
        device = "gpu"

        def detect_batch(self, images):
            calls.append(len(images))
            assert threading.current_thread() is threading.main_thread()
            if len(calls) == 2:
                raise RuntimeError("球检测中断")
            return [[(15, 10)]] * len(images)

        def close(self):
            closed.append(True)

    register_ball_detector("v21ball", Detector)
    info = {}
    cfg = ComputeConfig(mode="hybrid", pose_device="cpu", ball_backend="v21ball", batch_size=3)
    seq, ball = scheduled_analysis(path, cfg, "v21pair", info, track_ball=True)
    assert calls == [3, 3] and closed == [True]
    assert "球检测中断" in info["ball_fallback"] and info["ball_device"] == "cpu"
    assert len(seq[1].frames) == 7 and not ball.points
    info = {}
    _, ball = scheduled_analysis(path, cfg, "v21pair", info, track_ball=True)
    assert calls[-3:] == [3, 3, 1] and info["ball_device"] == "gpu"
    assert [p.frame_index for p in ball.points] == list(range(7))


@pytest.mark.parametrize("backend", ["tracknet_gpu", "yolo_ball_gpu"])
def test_missing_weights_strict_and_fallback(workspace, backend):
    register_pose_backend("v21pair", Pair)
    path = make_synthetic_video(workspace/"test.mp4", _synthetic_sequence(5))
    for mode in ("gpu", "hybrid"):
        cfg = ComputeConfig(mode=mode, pose_device="cpu", ball_backend=backend)
        if mode == "gpu":
            with pytest.raises(RuntimeError, match="ball_weights"):
                scheduled_analysis(path, cfg, "v21pair", {}, track_ball=True)
        else:
            info = {}
            scheduled_analysis(path, cfg, "v21pair", info, track_ball=True)
            assert "ball_weights" in info["ball_fallback"] and info["ball_backend"] == "motion_cpu"


def test_yolo_ball_filter_and_fp16(workspace):
    weights = workspace/"ball.pt"
    weights.touch()
    image = np.zeros((100, 100, 3), np.uint8)
    image[20:26, 10:16] = 230
    boxes = _tensor([[10, 20, 16, 26, .8, 32], [1, 1, 5, 5, .7, 32],
                     [0, 0, 50, 50, .99, 32], [10, 20, 16, 26, .9, 0]])
    with patch("mtt.ball.load_yolo") as load:
        model = load.return_value
        model.names = {0: "person", 32: "sports ball"}
        model.predict.return_value = [SimpleNamespace(boxes=boxes), SimpleNamespace(boxes=None)]
        detector = YoloBallDetector(weights)
        assert detector.detect_batch([image, image]) == [[(13, 23)], []]
        assert model.predict.call_args.kwargs == dict(device=0, classes=[32], half=True, verbose=False)
        model.names = {0: "custom"}
        detector = YoloBallDetector(weights, use_fp16=False)
        assert detector.detect_batch([image, image]) == [[(13, 23)], []]
        assert not model.predict.call_args.kwargs["half"]


@pytest.mark.filterwarnings("ignore:.*torch.jit.*deprecated:DeprecationWarning")
def test_tracknet_cuda_sliding_window(workspace):
    torch = _cuda()

    class Peak(torch.nn.Module):
        def forward(self, x):
            return x[:, 0:1] * x[:, 4:5] * x[:, 8:9]

    path = workspace/"tiny.pt"
    torch.jit.trace(Peak(), torch.ones(1, 9, 16, 24)).save(str(path))
    from mtt.ball import _auto_backend
    assert _auto_backend(path) == "tracknet_gpu"
    frames = np.zeros((5, 16, 24, 3), np.uint8)
    for i in range(5):
        frames[i, 10, 5:7, 2-i%3] = 255
    with closing(TrackNetBallDetector(path, size=(24, 16))) as detector:
        assert detector.detect_batch(list(frames[:2])) == [[], []]
        assert detector.detect_batch(list(frames[2:])) == [[(5.5, 10)], [], []]


def test_onnx_static_batch_tail(workspace, monkeypatch):
    path = workspace/"tracknet.onnx"
    path.touch()
    provider = "CUDAExecutionProvider"
    model = SimpleNamespace(get_providers=lambda: [provider], disable_fallback=lambda: None,
                            get_inputs=lambda: [SimpleNamespace(name="x", type="tensor(float)", shape=[2, 9, 8, 8])])
    batches = []

    def predict(_, inputs):
        batches.append(inputs["x"].shape)
        return [inputs["x"][:, 6:7]]

    model.run = predict
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(get_available_providers=lambda: [provider],
                                                                    InferenceSession=lambda *a, **k: model))
    detector = TrackNetBallDetector(path)
    image = np.zeros((16, 16, 3), np.uint8)
    image[4:6, 6:8, 2] = 255
    assert detector.detect_batch([image]*5) == [[], []] + [[(6, 4)]]*3
    assert batches == [(2, 9, 8, 8)]*2 and not detector.fp16_active


def test_cuda_auto_yolo_ball(workspace, monkeypatch):
    """使用本地架构随机初始化的检测头，仅验证批推理和调度。"""
    _cuda()
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(workspace))
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    yolo = pytest.importorskip("ultralytics")
    path = workspace/"ball.pt"
    model = yolo.YOLO("yolo11n.yaml", task="detect")
    model.model.names[32] = "sports ball"
    model.save(str(path))
    register_pose_backend("v21pair", Pair)
    video = make_synthetic_video(workspace/"test.mp4", _synthetic_sequence(5))
    config = ComputeConfig(mode="hybrid", pose_device="cpu", ball_weights=str(path), batch_size=3)
    info = {}
    scheduled_analysis(video, config, "v21pair", info, track_ball=True)
    assert info["ball_backend"] == "yolo_ball_gpu" and info["ball_device"] == "gpu"
    assert info["batch_size"] == 3 and info["fp16_active"] and info["gpu_name"]


def test_cli_performance_options(workspace, monkeypatch):
    path = make_synthetic_video(workspace/"test.mp4", _synthetic_sequence(4))
    monkeypatch.setitem(sys.modules["mtt.pose"]._BACKENDS, "mediapipe", lambda **kw: Pair())
    with patch("mtt.__main__.analyze_video", wraps=analyze_video) as analyze:
        main(["analyze", str(path), "--out", str(workspace), "--batch-size", "3",
              "--no-fp16", "--no-pipeline", "--gpu-weights", "pose.pt",
              "--ball-backend", "motion_cpu", "--ball-weights", "ball.pt"])
        cfg = analyze.call_args.kwargs["compute_config"]
        assert cfg.ball_weights == "ball.pt" and cfg.gpu_weights == "pose.pt"
        assert not cfg.use_fp16 and not cfg.use_pipeline and cfg.ball_backend == "motion_cpu"
    info = json.loads((workspace/"report.json").read_text(encoding="utf8"))["metadata"]
    assert info["batch_size"] == 3 and not info["pipeline_active"]
    with pytest.raises(SystemExit) as exc:
        main(["analyze", str(path), "--batch-size", "65"])
    assert exc.value.code == 1


def test_streamlit_performance_options(workspace, monkeypatch):
    with patch("tempfile.TemporaryDirectory", return_value=SimpleNamespace(name=str(workspace))):
        from streamlit.testing.v1 import AppTest

    script = Path(__file__).resolve().parents[1]/"app.py"
    monkeypatch.chdir(workspace)
    app = AppTest.from_file(str(script), default_timeout=30).run()

    def widget(items, label):
        return next(item for item in items if item.label == label)

    widget(app.selectbox, "计算模式").select("混合").run()
    widget(app.number_input, "Batch 大小").set_value(7)
    widget(app.checkbox, "FP16 半精度").uncheck()
    widget(app.checkbox, "CPU/GPU 并行流水线").uncheck()
    widget(app.checkbox, "启用云端教练点评").uncheck()
    widget(app.text_input, "本地 YOLO Pose 权重路径").set_value("missing_pose.pt")
    widget(app.selectbox, "球检测后端").select("tracknet_gpu").run()
    widget(app.text_input, "球检测权重路径").set_value("missing_ball.pt")
    path = make_synthetic_video(workspace/"test.mp4", _synthetic_sequence(4))
    app.file_uploader[0].set_value(("test.mp4", path.read_bytes(), "video/mp4"))
    app.run()
    with patch("mtt.pipeline.analyze_video", wraps=analyze_video) as analyze:
        app.button[0].click().run()
        assert not app.error and not app.exception
        cfg = analyze.call_args.kwargs["compute_config"]
        assert cfg.batch_size == 7 and not cfg.use_fp16 and not cfg.use_pipeline
        assert cfg.gpu_weights == "missing_pose.pt" and cfg.ball_weights == "missing_ball.pt"
        assert cfg.ball_backend == "tracknet_gpu"
    assert any("FP16 关" in c.value and "流水线 关" in c.value for c in app.caption)
    assert any("FPS" in c.value for c in app.caption)
