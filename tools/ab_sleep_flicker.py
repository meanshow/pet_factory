"""A/B 抓帧：对比 sleep「单帧 + 程序呼吸」与「两帧交叉淡入」的闪烁程度。

判据：连续帧的边缘能量差。交叉淡入会把两帧错位的眼睑线叠在一起，高梯度区差值明显上升；
亮度均值对这种双影不敏感，不能只看亮度。

用法：python tools/ab_sleep_flicker.py   （两次独立渲染：old / new）
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, r"D:\desktop\炼丹房\人工智能实践\pet_factory")

import numpy as np  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402
from PyQt6.QtCore import QTimer  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from player.pet_window import PetWindow  # noqa: E402

ROOT = Path(r"D:\desktop\炼丹房\人工智能实践\pet_factory")
SRC = ROOT / "data/pets/exusiai6"
OLD_SLEEP = {"frames": ["sleep_0.png", "sleep_1.png"], "fps": 2, "loop": True}


def make_variant(tag: str) -> Path:
    d = ROOT / f"data/_cache/pet_sleep_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    meta = json.loads((SRC / "meta.json").read_text(encoding="utf-8"))
    if tag == "old":
        meta["actions"]["sleep"] = copy.deepcopy(OLD_SLEEP)
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    fd = d / "frames"
    fd.mkdir(exist_ok=True)
    for p in (SRC / "frames").glob("*.png"):
        q = fd / p.name
        if not q.exists():
            os.link(p, q)
    return d


def edge_energy(png: Path) -> np.ndarray:
    im = Image.open(png).convert("RGBA")
    g = np.asarray(im.convert("L").filter(ImageFilter.FIND_EDGES)).astype(np.float32)
    return np.where(np.asarray(im)[:, :, 3] > 40, g, 0.0)


def run(tag: str, step_ms: int = 60, n: int = 24) -> list[np.ndarray]:
    pet = make_variant(tag)
    outdir = ROOT / f"data/_cache/sleep_ab_{tag}"
    outdir.mkdir(parents=True, exist_ok=True)
    for f in outdir.glob("*.png"):
        f.unlink()
    app = QApplication(sys.argv)
    win = PetWindow(pet, scale=1.0)
    win.show()
    win.switch_action("sleep")
    k = [0]

    def grab():
        win.grab().save(str(outdir / f"f{k[0]:02d}.png"))
        k[0] += 1
        if k[0] >= n:
            app.quit()

    t = QTimer()
    t.timeout.connect(grab)
    t.start(step_ms)
    QTimer.singleShot(step_ms * (n + 6), app.quit)
    app.exec()
    return [edge_energy(outdir / f"f{i:02d}.png") for i in range(k[0])]


def score(frames: list[np.ndarray]) -> tuple[float, float]:
    if len(frames) < 2:
        return 0.0, 0.0
    d = [float(np.abs(frames[i] - frames[i - 1]).mean()) for i in range(1, len(frames))]
    return max(d), float(np.mean(d))


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "new"
    s = score(run(tag))
    print(tag.upper(), "frames captured, edge diff max/mean:", round(s[0], 2), round(s[1], 2), flush=True)
