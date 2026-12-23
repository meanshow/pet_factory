"""把动作帧的配色拉回参考图（Reinhard Lab 均值/方差迁移），抑制 AI 漂色。

PIL 的 "LAB" 模式不是 CIELAB，所以在 numpy 里显式做 sRGB → XYZ → Lab → sRGB。
"""
from __future__ import annotations

import numpy as np
from PIL import Image

_XYZ = np.array([[0.412453, 0.357580, 0.180423],
                 [0.212671, 0.715160, 0.072169],
                 [0.019334, 0.119193, 0.950227]])
_WHITE = np.array([0.95047, 1.0, 1.08883])


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 0) ** (1 / 2.4) - 0.055)


def _f(t: np.ndarray) -> np.ndarray:
    return np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16 / 116)


def _finv(t: np.ndarray) -> np.ndarray:
    return np.where(t ** 3 > 0.008856, t ** 3, (t - 16 / 116) / 7.787)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = _srgb_to_linear(rgb.reshape(-1, 3) / 255.0)
    xyz = (c @ _XYZ.T) / _WHITE
    f = _f(xyz)
    L = 116 * f[:, 1] - 16
    a = 500 * (f[:, 0] - f[:, 1])
    b = 200 * (f[:, 1] - f[:, 2])
    return np.stack([L, a, b], 1).reshape(rgb.shape)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    L = (lab.reshape(-1, 3)[:, 0] + 16) / 116
    a = lab.reshape(-1, 3)[:, 1] / 500
    b = lab.reshape(-1, 3)[:, 2] / 200
    fy, fx, fz = L, (L + a), (L - b)
    xyz = np.stack([_finv(fx), _finv(fy), _finv(fz)], 1) * _WHITE
    lin = xyz @ np.linalg.inv(_XYZ).T
    rgb = _linear_to_srgb(np.clip(lin, 0, 1)) * 255
    return np.clip(rgb, 0, 255).reshape(lab.shape).astype(np.uint8)


def _fg_mask(rgb: np.ndarray, thr: int = 238) -> np.ndarray:
    arr = rgb.astype(np.int16)
    return ~((arr[..., 0] > thr) & (arr[..., 1] > thr) & (arr[..., 2] > thr))


def transfer(ref: Image.Image, target: Image.Image, strength: float = 0.8) -> Image.Image:
    r = np.asarray(ref.convert("RGB"))
    t = np.asarray(target.convert("RGB"))
    if t.shape != r.shape:
        t = np.asarray(target.convert("RGB").resize(ref.size, Image.LANCZOS))
    rl, tl = rgb_to_lab(r), rgb_to_lab(t)
    rm, tm = _fg_mask(r), _fg_mask(t)
    if rm.sum() < 200 or tm.sum() < 200:
        return target
    rp, tp = rl[rm], tl[tm]
    r_mean, r_std = rp.mean(0), rp.std(0) + 1e-6
    t_mean, t_std = tp.mean(0), tp.std(0) + 1e-6
    mapped = (tl - t_mean) * (r_std / t_std) + r_mean
    out_lab = tl + strength * (mapped - tl)
    out = lab_to_rgb(out_lab)
    mask = (tm * 255).astype(np.uint8)[..., None]
    out = np.where(mask > 0, out, t)
    return Image.fromarray(out.astype(np.uint8))
