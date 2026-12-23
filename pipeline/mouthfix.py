"""睡姿闭嘴：自动找嘴 + 用四周肤色拟合的二次曲面抹掉张嘴轮廓 + 画一条闭唇线。

不再写死坐标（原来 exusiai 用的 252,231 是硬编码），改成按"Q 版头像几何"定位：
chibi 头占身高约 40%，嘴落在竖直 0.22~0.34、水平 0.40~0.60 的窗口里，
取该窗口内最靠近中心的那块深色连通域，就是嘴（张嘴是环形描边，或是填色的暗椭圆）。

用法（预览）：
    python -m pipeline.mouthfix --frame data/pets/exusiai6/frames/sleep_0.png \
        --out data/_cache/mouthfix_preview.png --zoom data/_cache/mouthfix_zoom.png
"""
from __future__ import annotations

from collections import deque

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _components(mask: np.ndarray) -> list[dict]:
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    out = []
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y, x]:
                continue
            q = deque([(y, x)])
            seen[y, x] = True
            pts = []
            while q:
                cy, cx = q.popleft()
                pts.append((cy, cx))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
            ys = [p[0] for p in pts]
            xs = [p[1] for p in pts]
            out.append({"n": len(pts), "x0": min(xs), "x1": max(xs),
                        "y0": min(ys), "y1": max(ys)})
    return out


def find_mouth(rgb: Image.Image) -> tuple[int, int, int, int] | None:
    """返回 (cx, cy, rx, ry)；找不到返回 None。

    尺寸闸：Q 版嘴的描边宽度一般 8~32px（按 640 高画布），半轴上限 16/12。
    没有这道闸会把"大眼+睫毛"当成嘴，把鼻子到下巴整块抹平（新角色绿发那次就是）。
    """
    a = np.asarray(rgb.convert("RGB")).astype(np.float32)
    H, W = a.shape[:2]
    lum = a.mean(axis=2)
    win = (slice(int(H * 0.26), int(H * 0.37)), slice(int(W * 0.38), int(W * 0.62)))
    sub = lum[win]
    dark = sub < 125.0
    # 膨胀 1 圈：把 2px 描边的抗锯齿边一起算进 bbox，否则挖洞比描边小 → 整平后仍留一圈暗环
    dark = (dark | np.roll(dark, 1, 0) | np.roll(dark, -1, 0)
            | np.roll(dark, 1, 1) | np.roll(dark, -1, 1))
    cands = _components(dark)
    target = (int(W * 0.50), int(H * 0.31))
    best = None
    for c in cands:
        cw, ch = c["x1"] - c["x0"] + 1, c["y1"] - c["y0"] + 1
        if not (6 <= cw <= 34 and 4 <= ch <= 26):     # 尺寸闸
            continue
        if not (0.5 <= cw / max(1, ch) <= 2.4):        # 嘴略横长，不像竖条
            continue
        if c["n"] < 18:                                # 至少一圈描边
            continue
        cx = int(W * 0.38) + (c["x0"] + c["x1"]) / 2
        cy = int(H * 0.26) + (c["y0"] + c["y1"]) / 2
        # 周围必须是皮肤：嘴是"被脸包着的一小块"，头发/刘海/描边会被这条否掉
        rx_, ry_ = cw / 2, ch / 2
        yy, xx = np.mgrid[0:H, 0:W]
        rr = np.sqrt(((xx - cx) / max(rx_, 1)) ** 2 + ((yy - cy) / max(ry_, 1)) ** 2)
        band = (rr > 1.6) & (rr < 2.4)
        if float((lum[band] > 195).mean()) < 0.75:
            continue
        # 张嘴的内部是"嘴唇环包着一块亮皮肤"；头发丝/睫毛线是实心暗块，内部不够亮
        inner = rr <= 0.9
        if float((lum[inner] > 195).mean()) < 0.65:
            continue
        d = ((cx - target[0]) ** 2 + (cy - target[1]) ** 2) ** 0.5
        if best is None or d < best[0]:
            best = (d, cx, cy, cw, ch)
    if best is None:
        return None
    _, cx, cy, cw, ch = best
    return int(cx), int(cy), max(3, cw // 2 + 1), max(3, ch // 2 + 1)


def erase(rgb: Image.Image, cx: int, cy: int, rx: int, ry: int,
          ring_lo: float = 1.5, ring_hi: float = 2.8) -> Image.Image:
    a = np.asarray(rgb.convert("RGB")).astype(np.float64)
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    lum = a.mean(axis=2)
    ann = (r > ring_lo) & (r < ring_hi) & (lum > 200)
    X, Y = (xx - cx) / rx, (yy - cy) / ry
    G = np.stack([np.ones_like(X), X, Y, X * Y, X * X, Y * Y, X * X * Y, X * Y * Y], -1)
    sol = np.array([np.linalg.lstsq(G[ann], a[ann, c], rcond=None)[0] for c in range(3)])
    surf = np.einsum("ijp,cp->ijc", G, sol)
    inside = r <= ring_lo
    out = a.copy()
    out[inside] = surf[inside]
    mask = Image.new("L", rgb.size, 0)
    ImageDraw.Draw(mask).ellipse([cx - rx * ring_lo, cy - ry * ring_lo,
                                  cx + rx * ring_lo, cy + ry * ring_lo], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(max(2, int(rx * 0.3))))
    return Image.composite(Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), rgb.convert("RGB"), mask)


def draw_lips(img: Image.Image, cx: int, cy: int, half: int, color=(150, 80, 84),
              ss: int = 4) -> Image.Image:
    big = img.resize((img.width * ss, img.height * ss), Image.LANCZOS)
    d = ImageDraw.Draw(big)
    pts = [(cx - half, cy - 0.4), (cx - 2, cy + 0.7), (cx + 2, cy + 0.7), (cx + half, cy - 0.4)]
    d.line([(x * ss, y * ss) for x, y in pts], fill=color, width=2 * ss)
    return big.resize(img.size, Image.LANCZOS)


def close_mouth(rgb: Image.Image, mouth: tuple[int, int, int, int] | None = None
                ) -> tuple[Image.Image, tuple[int, int, int, int] | None]:
    m = mouth or find_mouth(rgb)
    if m is None:
        return rgb, None
    cx, cy, rx, ry = m
    out = erase(rgb, cx, cy, rx, ry)
    half = int(np.clip(round(rx * 0.45), 4, 10))
    return draw_lips(out, cx, cy, half), m


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zoom", default="")
    a = ap.parse_args()
    im = Image.open(a.frame).convert("RGBA")
    bb = im.split()[3].getbbox()
    body = im.crop(bb).convert("RGB")
    new, m = close_mouth(body)
    if m is None:
        print("mouth not found", flush=True)
    else:
        cx, cy, rx, ry = m
        print("mouth", cx, cy, rx, ry, flush=True)
    full = Image.new("RGBA", im.size, (0, 0, 0, 0))
    full.paste(new.convert("RGBA"), bb)
    full.putalpha(im.split()[3])
    full.save(a.out)
    if a.zoom and m is not None:
        cx, cy, rx, ry = m
        k = 12
        box = (cx - rx * 3, cy - ry * 3, cx + rx * 3, cy + ry * 3)
        z = new.crop(tuple(int(v) for v in box))
        z = z.resize((z.width * k, z.height * k), Image.LANCZOS)
        z.save(a.zoom)
    print("saved", a.out, flush=True)

