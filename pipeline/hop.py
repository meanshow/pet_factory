"""单帧跳跃：只拿一张站立帧，靠"上移 → 纵向收缩 → 纵向伸长 → 下移"出整套跳。

为什么不用逐姿势重出图：跳跃需要身体上移/拉伸，逐帧重出会换手换衣换发型；
而纵向缩放 + 平移只有几何变化，同一张像素，一致性 100%。

细节：
- 纵向缩放以 sprite 底边（脚底）为锚，宽度不变，所以脚落地位置不漂。
- 上移量自动 clamp 到画布顶部剩余空间，避免裁掉耳朵/呆毛。
- 缩放走 3× 超采样再降采样，避免 1px 锯齿和边缘发虚。

用法：
    python -m pipeline.hop --frame data/pets/x/frames/idle_0.png --out data/_cache/hop
"""
from __future__ import annotations

from PIL import Image

# (相对 sprite 高度的上移比例, 纵向缩放)
# 原地 → 上移 → 顶点收缩 → 下落伸长 → 落地压扁 → 回正
STAGES = (
    (0.000, 1.000),
    (-0.030, 1.000),
    (-0.0625, 0.950),
    (-0.012, 1.000),
    (0.000, 0.982),
    (0.000, 1.000),
)


def hop(frame: Image.Image, stages=STAGES, ss: int = 3) -> list[Image.Image]:
    """frame: 画布尺寸的 RGBA。返回与 stages 等长的帧列表。

    纵向缩放与上移是联立的：抬底 dy 后，sprite 高度不能超过 (底边 + dy)，
    否则头顶会被画布裁掉。素材普遍贴顶（顶部只有 ~8px 余量），所以"跳起"
    只能靠"抬底 + 纵向压缩"共同表达，这也是像素动画里的 squash 手法。
    """
    w, h = frame.size
    bb = frame.getchannel("A").getbbox()
    if bb is None:
        return [frame.copy() for _ in stages]
    x0, _, x1, bottom = bb
    body = frame.crop(bb)
    bw, bh = body.size

    out = []
    for dy_ratio, sy in stages:
        dy = round(dy_ratio * bh)
        limit = (bottom + dy) / bh          # 顶部刚好 0 时的最大缩放
        sy = min(sy, max(limit, 0.5))
        nh = max(2, round(bh * sy))
        big = body.resize((bw * ss, bh * ss), Image.LANCZOS)
        scaled = big.resize((bw, nh), Image.LANCZOS)
        canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        canvas.paste(scaled, (x0, bottom - nh + dy), scaled)
        out.append(canvas)
    return out


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="hop")
    a = ap.parse_args()
    src = Image.open(a.frame).convert("RGBA")
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    frames = hop(src)
    for i, im in enumerate(frames):
        im.save(d / f"{a.prefix}_{i}.png")
    print("saved", len(frames), "frames →", d, flush=True)
