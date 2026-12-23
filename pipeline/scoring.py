"""候选评分：IP-Adapter 的 CLIP 编码器做相似度 + 主色匹配 + Q 版体态判断。"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image

from config import IP_ADAPTER_DIR, IP_ENCODER_SUBFOLDER


@lru_cache(maxsize=1)
def _encoder():
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    d = IP_ADAPTER_DIR / IP_ENCODER_SUBFOLDER
    model = CLIPVisionModelWithProjection.from_pretrained(str(d)).eval()
    proc = CLIPImageProcessor()
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    return model, proc


def offload():
    """把评分用的 CLIP 视觉编码器挪回 CPU（8G 显存下它和 SD 同住会触发换页，出图慢 5~8 倍）。"""
    try:
        if _encoder.cache_info().currsize:
            model, _ = _encoder()
            model.to("cpu")
    except Exception:
        pass
    _encoder.cache_clear()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def embed(img: Image.Image) -> np.ndarray:
    import torch

    model, proc = _encoder()
    dev = next(model.parameters()).device
    px = proc(images=img.convert("RGB"), return_tensors="pt").pixel_values.to(dev, dtype=model.dtype)
    with torch.no_grad():
        f = model(px).image_embeds
    f = f / f.norm(dim=-1, keepdim=True)
    return f[0].float().cpu().numpy()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def _foreground(img: Image.Image, bg_thresh: int = 242) -> np.ndarray:
    arr = np.asarray(img.convert("RGB")).astype(np.int16)
    fg = ~((arr[..., 0] > bg_thresh) & (arr[..., 1] > bg_thresh) & (arr[..., 2] > bg_thresh))
    return arr, fg


def _kmeans(px: np.ndarray, k: int = 6, iters: int = 8) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    c = px[rng.choice(len(px), size=min(k, len(px)), replace=False)].astype(np.float32)
    for _ in range(iters):
        d = ((px[:, None, :] - c[None, :, :]) ** 2).sum(-1)
        lab = d.argmin(1)
        for i in range(len(c)):
            if (lab == i).any():
                c[i] = px[lab == i].mean(0)
    w = np.array([(lab == i).sum() for i in range(len(c))], dtype=np.float32)
    return c, w / w.sum()


def palette(img: Image.Image, k: int = 6) -> tuple[np.ndarray, np.ndarray]:
    arr, fg = _foreground(img)
    px = arr[fg]
    if len(px) < 10:
        px = arr.reshape(-1, 3)
    step = max(1, len(px) // 20000)
    return _kmeans(px[::step].astype(np.float32), k)


def color_score(ref: Image.Image, cand: Image.Image) -> float:
    """主色加权最近邻匹配，0~1。"""
    c1, w1 = palette(ref)
    c2, w2 = palette(cand)
    d = np.sqrt(((c1[:, None, :] - c2[None, :, :]) ** 2).sum(-1)) / 441.7
    sim = np.zeros(len(c1))
    for i in range(len(c1)):
        j = int(d[i].argmin())
        sim[i] = 1.0 - d[i, j] * min(1.0, 3.0 * w2[j])  # 权重小的配色容许更大的偏差
    return float((sim * w1).sum())


def chibi_score(img: Image.Image) -> float:
    """Q 版体态：头部宽度占比高、最宽处偏上。"""
    arr, fg = _foreground(img)
    solid = fg
    ys, xs = np.where(solid)
    if len(ys) == 0:
        return 0.0
    top, bot = ys.min(), ys.max()
    h = bot - top + 1
    rows = solid.sum(1)
    widths = rows[top:bot + 1]
    # 去掉手臂等零星行，用 3 行平滑
    widths = np.convolve(widths, np.ones(3) / 3, mode="same")
    top_band = widths[: max(2, int(h * 0.22))].mean()
    wide = widths.max()
    argmax_r = widths.argmax() / max(h - 1, 1)
    head_ratio = top_band / max(wide, 1)
    return float(0.6 * np.clip((head_ratio - 0.33) / 0.27, 0, 1) + 0.4 * np.clip((0.42 - argmax_r) / 0.22, 0, 1))


def score(ref: Image.Image, cand: Image.Image, ref_embed: np.ndarray | None = None) -> dict:
    e = ref_embed if ref_embed is not None else embed(ref)
    cs = cosine(e, embed(cand))
    col = color_score(ref, cand)
    ch = chibi_score(cand)
    return {"clip": cs, "color": col, "chibi": ch,
            "total": 0.45 * cs + 0.35 * col + 0.20 * ch}
