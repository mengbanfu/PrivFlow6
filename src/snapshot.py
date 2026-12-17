"""Translate published paths to the names used in the immutable P2 manifest."""

from hashlib import file_digest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "src": "01_项目源码",
    "data": "03_数据集与评测",
    "training": "04_模型训练",
    "repro": "11_复现实验与质量核验",
}


def original_name(path: Path) -> str:
    first, *rest = path.relative_to(ROOT).parts
    return "/".join([NAMES[first], *rest])


def frozen_digest(path: Path) -> str:
    """Only the import path in the preference generator changed at publication."""
    if path == ROOT / "training/scripts/preferences.py":
        original = ROOT / "repro/frozen/training/scripts/preferences.py"
        expected = original.read_bytes().replace("ROOT/'01_项目源码'".encode(), b"ROOT/'src'", 1)
        if path.read_bytes() != expected:
            raise ValueError("偏好数据生成逻辑已改变")
        path = original
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()
