"""sleep 闭嘴重建：抹掉张嘴轮廓 + 画一条闭唇线，再 place + squash 落到 sleep_*.png。

要点（踩过的坑写在 README 已知问题第 11 条）：
1. 不要 img2img 改闭唇——这张脸的"惊讶小嘴"是模型强先验，strength 0.34~0.42 六个 seed 全部失败。
2. 不要"填平"嘴区——任何常数/均值填补都会在边缘留下比周围亮或暗的色块（用户看到的黑圈）。
   正确做法是用环外纯肤色拟合一个二次曲面，把椭圆内按曲面重绘：颜色与四周梯度连续，没有边界。
3. 唇线用 4× 超采样绘制再降采样，避免 1px 白边。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, r"D:\desktop\炼丹房\人工智能实践\pet_factory")

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

from pipeline.matting import extract_subject  # noqa: E402

ROOT = Path(r"D:\desktop\炼丹房\人工智能实践\pet_factory")
BAND = ROOT / "data/_cache/eye_closed_band.png"
CANVAS = (573, 654)
W, H, BOTTOM = 508, 640, 6

CX, CY, RX, RY = 252, 231, 17, 13   # 512×768 上张嘴椭圆
LIP_COLOR = (150, 80, 84)
LIP_HALF = 5


def erase_mouth(img: Image.Image) -> Image.Image:
    a = np.asarray(img.convert("RGB")).astype(np.float64)
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    r = np.sqrt(((xx - CX) / RX) ** 2 + ((yy - CY) / RY) ** 2)
    lum = a.mean(axis=2)
    ann = (r > 1.5) & (r < 2.6) & (lum > 205)      # 环外纯肤色
    X, Y = (xx - CX) / RX, (yy - CY) / RY
    G = np.stack([np.ones_like(X), X, Y, X * Y, X * X, Y * Y, X * X * Y, X * Y * Y], -1)
    sol = np.array([np.linalg.lstsq(G[ann], a[ann, c], rcond=None)[0] for c in range(3)])
    surf = np.einsum("ijp,cp->ijc", G, sol)
    inside = r <= 1.5
    out = a.copy()
    out[inside] = surf[inside]
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).ellipse([CX - RX * 1.5, CY - RY * 1.5, CX + RX * 1.5, CY + RY * 1.5], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(5))
    return Image.composite(Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), img.convert("RGB"), mask)


def draw_lips(img: Image.Image, ss: int = 4) -> Image.Image:
    big = img.resize((img.width * ss, img.height * ss), Image.LANCZOS)
    d = ImageDraw.Draw(big)
    pts = [(CX - LIP_HALF, CY - 1.2), (CX - 3, CY + 0.4), (CX - 1, CY + 0.8),
           (CX + 1, CY + 0.8), (CX + 3, CY + 0.4), (CX + LIP_HALF, CY - 1.2)]
    d.line([(x * ss, y * ss) for x, y in pts], fill=LIP_COLOR, width=2 * ss)
    return big.resize(img.size, Image.LANCZOS)


def frame(clean: Image.Image, sy: float, dy: int = 0) -> Image.Image:
    rgba = extract_subject(clean)
    sp = rgba.crop(rgba.split()[3].getbbox()).resize((W, H), Image.LANCZOS)
    h = round(H * sy)
    sp = sp.resize((W, h), Image.LANCZOS)
    c = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    c.paste(sp, (32, CANVAS[1] - BOTTOM - dy - h), sp)
    return c


if __name__ == "__main__":
    clean = draw_lips(erase_mouth(Image.open(BAND)))
    clean.save(ROOT / "data/_cache/eye_closed_mouthclean.png")
    for sy, dy, name in ((0.955, 0, "sleep_0"), (0.935, 2, "sleep_1")):
        f = frame(clean, sy, dy)
        f.save(ROOT / f"data/pets/exusiai6/frames/{name}.png")
        print("saved", name, f.split()[3].getbbox(), flush=True)
