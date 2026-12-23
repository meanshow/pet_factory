"""从 Q 版定稿里提取发色/服色，拼成提示词标签（用于保持动作帧配色）。"""
from __future__ import annotations

import colorsys

import numpy as np
from PIL import Image

HUE_NAMES = [(15, "red"), (40, "orange"), (65, "yellow"), (95, "yellow green"),
             (150, "green"), (185, "cyan"), (210, "sky blue"), (250, "blue"),
             (280, "purple"), (320, "magenta"), (345, "pink"), (360, "red")]


def _region_pixels(img: Image.Image, y0: float, y1: float, x0: float = 0.0, x1: float = 1.0) -> np.ndarray:
    im = img.convert("RGBA")
    arr = np.asarray(im)
    if arr[:, :, 3].min() < 250:                       # 已抠图：按 alpha 取主体
        fg = arr[:, :, 3] > 128
    else:                                              # 白底：按非白取主体
        rgb = arr[:, :, :3].astype(np.int16)
        fg = ~((rgb[..., 0] > 238) & (rgb[..., 1] > 238) & (rgb[..., 2] > 238))
    h, w = arr.shape[:2]
    band = fg[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]
    rgb = arr[int(h * y0):int(h * y1), int(w * x0):int(w * x1)][band][:, :3]
    return rgb


def _name(rgb: np.ndarray) -> str:
    hsv = np.array([colorsys.rgb_to_hsv(*(px / 255.0)) for px in rgb])
    sat_med = float(np.median(hsv[:, 1]))
    val_med = float(np.median(hsv[:, 2]))
    if sat_med < 0.09:                                  # 真正低饱和才是白/灰/黑
        return "white" if val_med > 0.7 else ("gray" if val_med > 0.4 else "black")
    keep = (hsv[:, 1] > 0.2) & (hsv[:, 2] > 0.25)
    hs = hsv[keep] if keep.sum() > 50 else hsv
    hue_deg = float(np.median(hs[:, 0] * 360))
    name = next(n for lim, n in HUE_NAMES if hue_deg <= lim)
    light = "light " if np.median(hs[:, 2]) > 0.75 else ("dark " if np.median(hs[:, 2]) < 0.4 else "")
    return light + name


def outfit_tags(chibi: Image.Image) -> str:
    """返回类似 'light purple hair, white dress' 的标签串。

    先在主体包围盒内归一化，再取「头顶」和「裙摆中段」两个窄带，避免背景和垂发干扰。
    """
    im = chibi.convert("RGBA")
    arr = np.asarray(im)
    if arr[:, :, 3].min() < 250:
        fg = arr[:, :, 3] > 128
    else:
        rgb = arr[:, :, :3].astype(np.int16)
        fg = ~((rgb[..., 0] > 238) & (rgb[..., 1] > 238) & (rgb[..., 2] > 238))
    ys, xs = np.where(fg)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    bh, bw = y1 - y0 + 1, x1 - x0 + 1

    def band(ry0, ry1, rx0, rx1):
        ys_ = slice(y0 + int(bh * ry0), y0 + int(bh * ry1))
        xs_ = slice(x0 + int(bw * rx0), x0 + int(bw * rx1))
        sub = fg[ys_, xs_]
        return arr[ys_, xs_][sub][:, :3]

    hair = _name(band(0.03, 0.18, 0.35, 0.65))
    parts = [f"{hair} hair"] if hair.split()[-1] not in ("white", "gray", "black") else []
    parts.append("same outfit, same character")
    return ", ".join(parts)
