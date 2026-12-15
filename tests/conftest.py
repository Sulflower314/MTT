from pathlib import Path
import shutil
from uuid import uuid4

import pytest


@pytest.fixture
def workspace():
    """测试产物只写入项目内独立目录，兼容受限 Windows 环境。"""
    root = Path(__file__).resolve().parents[1]
    path = root / (".mtt-test-" + uuid4().hex)
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path)
