"""桌宠播放器入口。

    python main.py --pet data/pets/mypet --scale 0.55
"""
from __future__ import annotations

import sys
from pathlib import Path

from PyQt6.QtWidgets import QApplication

from player.pet_window import DISPLAY_HEIGHT, PetWindow


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--pet", default="data/pets/mypet", help="宠物目录（含 meta.json）")
    ap.add_argument("--scale", type=float, default=None,
                    help=f"显示缩放，默认按 {DISPLAY_HEIGHT}px 高自动计算")
    ap.add_argument("--height", type=int, default=None,
                    help="直接指定桌面显示高度（像素），优先于 --scale")
    ap.add_argument("--stats", action="store_true", help="每秒打印渲染 fps / dt 抖动")
    a = ap.parse_args()

    scale = a.scale
    if a.height:
        import json

        ch = json.loads((Path(a.pet) / "meta.json").read_text(encoding="utf-8"))["canvas"][1]
        scale = a.height / ch

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    w = PetWindow(Path(a.pet), scale, stats=a.stats)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
