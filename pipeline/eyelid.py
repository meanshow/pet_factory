"""闭眼合成（几何法）：在已有帧上把眼睛改成闭眼，不重绘、不改变画风。

为什么不用 img2img：`blink/sleep` 的眼带重绘对"大眼+深色刘海"的角色强度不够，
0.62 完全不动、拉高又会改刘海和眼型。几何法只做三件事——填皮肤、画眼睑弧、
补睫毛，结果和原图同一套线条语言，不会出现"换了个画风"。

适用条件：眼睛坐标要准（`--eyes "cx,cy,rx,ry;..."`，可先跑 `--grid` 出刻度图量）。
自动定位只在"虹膜与头发色差大"时可靠，绿发绿眼这类会分不开，所以这里坚持人工给坐标。

用法：
    python -m pipeline.eyelid --frame data/pets/x/frames/sleep_0.png --out out.png \
        --eyes "213,137,14,18;263,137,13,18"
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _skin_around(a: np.ndarray, cx: int, cy: int, rx: int, ry: int,
                 alpha: np.ndarray | None = None) -> np.ndarray:
    """取眼睛正下方的脸颊皮肤中位色（避开腮红、头发、透明区）。"""
    H, W = a.shape[:2]
    y0, y1 = min(int(cy + ry * 0.85), H - 1), min(int(cy + ry * 1.9) + 1, H)
    x0, x1 = max(cx - int(rx * 1.1), 0), min(cx + int(rx * 1.1) + 1, W)
    patch = a[y0:y1, x0:x1].reshape(-1, 3)
    if alpha is not None:
        ok = alpha[y0:y1, x0:x1].reshape(-1) > 250
        patch = patch[ok]
    if patch.size == 0:
        return np.array([247.0, 231.0, 224.0], dtype=np.float32)
    v = patch.max(axis=1)
    sat = (v - patch.min(axis=1)) / np.maximum(v, 1)
    keep = (v > 200) & (sat < 0.22)          # 高亮、低饱和 = 皮肤；腮红 sat 偏高会被排除
    use = patch[keep] if keep.sum() >= 25 else patch[patch.mean(axis=1).argsort()[-25:]]
    return np.median(use, axis=0)


def close_eyes(rgb: Image.Image, eyes, lash=(62, 40, 38), feather: int = 1) -> Image.Image:
    a = np.asarray(rgb.convert("RGB")).astype(np.float32).copy()
    H, W = a.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    v = a.max(axis=2)
    r_ch, g_ch, b_ch = a[..., 0], a[..., 1], a[..., 2]
    alpha_ch = np.asarray(rgb.convert("RGBA"))[:, :, 3]

    base = a.copy()
    fill = np.zeros((H, W), dtype=bool)
    for cx, cy, rx, ry in eyes:
        skin = _skin_around(base, cx, cy, rx, ry, alpha_ch)
        m = (((xx - cx) / (rx * 1.30)) ** 2 + ((yy - cy + 1) / (ry * 1.20)) ** 2) <= 1.0
        # 整块覆盖（保留原眼线会在边缘糊成灰雾），眼睑线条自己画
        m = m.copy()
        fill |= m
        soft = Image.fromarray((m * 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(max(feather, 1)))
        al = (np.asarray(soft).astype(np.float32) / 255.0)[..., None]
        a = a * (1 - al) + skin[None, None, :] * al

    im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    # 线条在 4× 上画再降采样，避免 3px 黑线在 200px 桌宠尺寸下出现锯齿
    S = 4
    for cx, cy, rx, ry in eyes:
        pad = max(rx, ry) + 8
        x0, y0 = max(cx - pad, 0), max(cy - pad, 0)
        x1, y1 = min(cx + pad, im.width), min(cy + pad, im.height)
        sub = im.crop((x0, y0, x1, y1)).resize(((x1 - x0) * S, (y1 - y0) * S), Image.LANCZOS)
        d = ImageDraw.Draw(sub)
        lx, ly = (cx - x0) * S, (cy - y0) * S
        sag = ry * S * 0.34
        pts = []
        for t in np.linspace(-1.0, 1.0, max(13, rx * 3 + 5)):
            pts.append((lx + t * (rx * S * 0.98), ly - ry * S * 0.10 + (1 - t * t) * sag))
        d.line(pts, fill=lash, width=max(2, round(ry * S * 0.22)), joint="curve")
        # 眼尾两根短睫毛
        ex = lx + rx * S * 0.92
        ey = ly - ry * S * 0.10 + sag * 0.35
        for k in (0, 1):
            d.line([(ex - k * 2 * S, ey + k * 2 * S),
                    (ex + (5 + k * 3) * S, ey - (5 + k * 2) * S)],
                   fill=lash, width=max(2, round(ry * S * 0.10)))
        im.paste(sub.resize((x1 - x0, y1 - y0), Image.LANCZOS), (x0, y0))
    return im


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--eyes", default="", help='"cx,cy,rx,ry;cx,cy,rx,ry"')
    ap.add_argument("--zoom", type=int, default=1)
    a = ap.parse_args()
    src = Image.open(a.frame)
    eyes = []
    if a.eyes:
        for part in a.eyes.split(";"):
            if part.strip():
                eyes.append(tuple(int(v) for v in part.split(",")))
    if not eyes:
        raise SystemExit("需要 --eyes 坐标")
    out = close_eyes(src.convert("RGB"), eyes)
    if src.mode == "RGBA":
        out.putalpha(src.getchannel("A"))
    if a.zoom > 1:
        out = out.resize((out.width * a.zoom, out.height * a.zoom), Image.LANCZOS)
    out.save(a.out)
    print("→", a.out)
