"""主体抠图：isnet-anime ONNX（与 chibloom 同一套权重）。"""
from __future__ import annotations

from collections import deque
from functools import lru_cache

import numpy as np
from PIL import Image

from config import MATTING_MODEL

MODEL_SIZE = 1024
MEAN, STD = 0.5, 1.0


@lru_cache(maxsize=1)
def _session():
    import onnxruntime as ort

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    try:
        return ort.InferenceSession(str(MATTING_MODEL), providers=providers)
    except Exception:
        return ort.InferenceSession(str(MATTING_MODEL), providers=["CPUExecutionProvider"])


def matte(img: Image.Image) -> np.ndarray:
    """返回与原图同尺寸的 alpha（float32, 0~1）。"""
    sess = _session()
    rgb = img.convert("RGB").resize((MODEL_SIZE, MODEL_SIZE), Image.BILINEAR)
    x = np.asarray(rgb, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    x = np.transpose(x, (2, 0, 1))[None, ...]
    # isnet 的输入尺寸可能被固定为 1024，直接按 1x3x1024x1024 喂
    pred = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
    pred = (pred - pred.min()) / max(float(pred.max() - pred.min()), 1e-6)
    mask = Image.fromarray((pred * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
    return np.asarray(mask, dtype=np.float32) / 255.0


def largest_component(alpha: np.ndarray, thresh: float = 0.5) -> np.ndarray:
    """只保留面积最大的连通域，去掉漂浮小道具/零散笔触。"""
    solid = alpha > thresh
    h, w = solid.shape
    seen = np.zeros_like(solid, dtype=bool)
    best: list[tuple[int, int]] = []
    for y0 in range(0, h, 6):
        for x0 in range(0, w, 6):
            if not solid[y0, x0] or seen[y0, x0]:
                continue
            q, comp = deque([(y0, x0)]), []
            seen[y0, x0] = True
            while q:
                y, x = q.popleft()
                comp.append((y, x))
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < h and 0 <= nx < w and solid[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
            if len(comp) > len(best):
                best = comp
    keep = np.zeros_like(solid, dtype=bool)
    if best:
        ys, xs = np.array(best).T
        keep[ys, xs] = True
    return keep


def refine_alpha(alpha: np.ndarray, shrink_px: int = 1, feather: float = 1.0) -> np.ndarray:
    """边缘收缩 1px + 轻微羽化，压掉白底残留的亮边。"""
    from PIL import ImageFilter

    a = Image.fromarray((alpha * 255).astype(np.uint8))
    if shrink_px > 0:
        a = a.filter(ImageFilter.MinFilter(shrink_px * 2 + 1))
    if feather > 0:
        a = a.filter(ImageFilter.GaussianBlur(feather))
    out = np.asarray(a, dtype=np.float32) / 255.0
    # 内部区域仍是 255，腐蚀只发生在边缘，无需再用原 alpha 兜底
    return out


def extract_subject(img: Image.Image) -> Image.Image:
    """输入任意图片，输出透明底的单角色 RGBA。"""
    img = img.convert("RGBA")
    arr = np.asarray(img)
    a = arr[:, :, 3].astype(np.float32) / 255.0
    if a.min() > 0.9:  # 完全不透明 → 需要推理
        a = matte(img)
        a = largest_component(a)
    a = refine_alpha(a)
    out = arr.copy()
    out[:, :, 3] = (a * 255).astype(np.uint8)
    ys, xs = np.where(a > 0.35)
    pad = 2
    box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0),
           min(xs.max() + pad + 1, img.width), min(ys.max() + pad + 1, img.height))
    return Image.fromarray(out).crop(box)
