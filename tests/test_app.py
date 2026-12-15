from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mtt.pipeline import _synthetic_sequence
from mtt.video import make_synthetic_video


def test_app_demo_and_video_upload(workspace, monkeypatch):
    # AppTest 在导入时为内联脚本申请临时目录；本测试仅读取项目中的 app.py。
    with patch("tempfile.TemporaryDirectory", return_value=SimpleNamespace(name=str(workspace))):
        from streamlit.testing.v1 import AppTest

    script = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.chdir(workspace)
    app = AppTest.from_file(str(script), default_timeout=30).run()
    assert not app.exception and app.button[0].disabled
    app.button[1].click().run()
    assert not app.exception and not app.error
    assert app.metric[0].value == "3"
    assert app.get("video") and len(app.get("download_button")) == 6
    assert any("逐拍复盘" == box.label for box in app.selectbox)

    box = next(box for box in app.selectbox if box.label == "对比方式")
    box.select("上传参考视频").run()
    path = make_synthetic_video(workspace / "clip.mp4", _synthetic_sequence(3))
    for upload in app.file_uploader:
        upload.set_value(("clip.mp4", path.read_bytes(), "video/mp4"))
    app.run()
    assert not app.button[0].disabled and len(app.file_uploader) == 2
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.session_state["result"][0].metadata["reference_video"].endswith("reference.mp4")
