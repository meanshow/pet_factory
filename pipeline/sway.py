"""单帧摆动：以脚底为支点做小角度旋转，出一组"来回晃"的帧。

为什么不用逐姿势重出图：同一动作的多个姿势会换手换衣（模型自己重画），
而"一张帧 + 小角度旋转"只有几何变化，永远不会有左右手不一致。

用法：
    python -m pipeline.sway --frame data/pets/x/frames/wave_0.png --out data/_cache/sway
"""
from __future__ import annotations

import math

from PIL import Image

# 一个来回：0 → -6° → 0 → +6° → 0，配合 2px 纵向起伏
ANGLES = (0, -3, -5, -6, -4, 0, 3, 5, 6, 4)
BOBS = (0, -1, -2, -2, -1, 0, -1, -2, -2, -1)


def sway(frame: Image.Image, anchor: tuple[float, float] = (0.5, 0.95),
         ss: int = 2, angles=ANGLES, bobs=BOBS) -> list[Image.Image]:
    """frame: 画布尺寸的 RGBA；anchor: 旋转支点（相对画布，默认脚底）。"""
    w, h = frame.size
    ax, ay = anchor
    big = frame.resize((w * ss, h * ss), Image.LANCZOS)
    bx, by = ax * w * ss, ay * h * ss
    out = []
    for ang, bob in zip(angles, bobs):
        r = big.rotate(ang, resample=Image.BICUBIC, center=(bx, by), expand=False)
        small = r.resize((w, h), Image.LANCZOS)
        if bob:
            shifted = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            shifted.paste(small, (0, int(bob)), small)
            small = shifted
        out.append(small)
    return out


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = Image.open(a.frame).convert("RGBA")
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    for i, im in enumerate(sway(src)):
        im.save(d / f"wave_{i}.png")
    print("saved", len(ANGLES), "frames →", d, flush=True)
