"""修 sleep 帧嘴边的暗环：只重画环形轮廓，不整块重铺肤色。

原理：原来那圈是旧张嘴轮廓的残留（深棕 2px）。与其把整块嘴区填平（会留下色块），
不如只把"离嘴心 rin~rout 且偏暗"的像素用扩散法补成周围肤色，再补一条闭唇线。

用法：
    python tools/fix_sleep_mouth.py --frame data/pets/exusiai6/frames/sleep_0.png \
        --out data/_cache/sleep0_ringfix.png --cx 253 --cy 157
"""
from __future__ import annotations

import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def fix(path: str, out: str, cx: int, cy: int, rin: float = 5.0, rout: float = 20.0,
        thr: float = 208.0, lip_half: int = 7, iterations: int = 400) -> None:
    im = Image.open(path).convert("RGBA")
    bb = im.split()[3].getbbox()
    body = im.crop(bb)
    W, H = body.size
    arr = np.asarray(body.convert("RGB")).astype(np.float32)
    lum = arr.mean(axis=2)

    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    mask = (r > rin) & (r < rout) & (lum < thr)
    for _ in range(2):  # 把 2px 轮廓的抗锯齿边一起吃掉
        mask = (mask | np.roll(mask, 1, 0) | np.roll(mask, -1, 0)
                | np.roll(mask, 1, 1) | np.roll(mask, -1, 1))

    work = arr.copy()
    known = (~mask).astype(np.float32)[..., None]
    m3 = mask[..., None]
    for _ in range(iterations):
        acc = np.zeros_like(work)
        wsum = np.zeros_like(known)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            acc += np.roll(np.roll(work * known, dy, 0), dx, 1)
            wsum += np.roll(np.roll(known, dy, 0), dx, 1)
        fill = np.where(wsum > 0, acc / np.maximum(wsum, 1e-6), work)
        work = np.where(m3, fill, work)

    img = Image.fromarray(np.clip(work, 0, 255).astype(np.uint8))
    soft = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
    img = Image.composite(img.filter(ImageFilter.GaussianBlur(0.8)), img, soft)

    d = ImageDraw.Draw(img)
    d.line([(cx - lip_half, cy - 1), (cx - 2, cy + 0.8), (cx + 2, cy + 0.8),
            (cx + lip_half, cy - 1)], fill=(146, 74, 78), width=2)

    full = Image.new("RGBA", im.size, (0, 0, 0, 0))
    full.paste(img.convert("RGBA"), (bb[0], bb[1]))
    full.putalpha(im.split()[3])
    full.save(out)
    print("saved", out, "masked px", int(mask.sum()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cx", type=int, required=True)
    ap.add_argument("--cy", type=int, required=True)
    ap.add_argument("--rin", type=float, default=5.0)
    ap.add_argument("--rout", type=float, default=20.0)
    ap.add_argument("--thr", type=float, default=208.0)
    ap.add_argument("--lip", type=int, default=7)
    a = ap.parse_args()
    fix(a.frame, a.out, a.cx, a.cy, a.rin, a.rout, a.thr, a.lip)
