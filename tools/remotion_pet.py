"""给已有桌宠重做 wave / drag 动作帧（旧版 ±6° 挥手、-4° 拖拽太淡）。

    python tools/remotion_pet.py --pet data/pets/m3                  # 加宽画布 + 重做挥手/拖拽
    python tools/remotion_pet.py --pet data/pets/exusiai_stand --drag-only --no-repad
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.petbuild import refresh_motion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pet", required=True)
    ap.add_argument("--wave", action="store_true", help="重做挥手（默认都做）")
    ap.add_argument("--drag", action="store_true", help="重做拖拽（默认都做）")
    ap.add_argument("--drag-only", action="store_true")
    ap.add_argument("--wave-only", action="store_true")
    ap.add_argument("--no-repad", action="store_true", help="不加宽画布")
    a = ap.parse_args()

    wave = not a.drag_only
    drag = not a.wave_only
    if a.wave:
        wave = True
    if a.drag:
        drag = True
    info = refresh_motion(Path(a.pet), wave=wave, drag=drag, repad=not a.no_repad)
    print("→", a.pet, info)


if __name__ == "__main__":
    main()