"""动作帧生成：以 Q 版定稿为身份参考，按姿势重新出图 + 自动择优。"""
from __future__ import annotations

import numpy as np
from PIL import Image

from pipeline.generate import candidates, img2img
from pipeline.scoring import embed, score
from pipeline.tags import outfit_tags

POSES = {
    "wave": "waving one hand up, arm raised, happy smile",
    "hop": "jumping in the air, both arms up, knees bent, excited",
    "sleep": "eyes closed, head tilted down, sleeping while standing, relaxed",
    "drag": "startled, surprised expression, arms slightly up, flustered",
}


def _keyframes(base: Image.Image, name: str, tags: str, n: int = 2, ip: float = 0.78) -> Image.Image:
    """同一姿势出 n 张，按 与定稿的相似度 择优。颜色标签放最前面，避免被 CLIP 截断。"""
    from pipeline.generate import STYLE

    extra = f"{tags}, {POSES[name]}, {STYLE}"
    cands = candidates(base, extra=extra, n=n, steps=24, ip_scale=ip, prompt_style=False)
    be = embed(base)
    best = max(cands, key=lambda c: score(base, c, be)["total"])
    return best


def idle_frames(base: Image.Image, tags: str) -> list[Image.Image]:
    """待机两帧：定稿 + 轻微重心变化（低强度改写，几乎不变形）。"""
    sway = img2img(base, extra=f"slight weight shift, breathing, {tags}",
                   strength=0.3, steps=20, ip_scale=0.85, seed=42)
    return [base, sway]


def make_actions(base: Image.Image, n: int = 2, extra: str = "") -> dict[str, list[Image.Image]]:
    tags = outfit_tags(base)
    if extra:
        tags = f"{tags}, {extra}"
    frames: dict[str, list[Image.Image]] = {"idle": idle_frames(base, tags)}
    for name in POSES:
        frames[name] = [_keyframes(base, name, tags, n=n)]
    frames["blink"] = [add_blink(frames["idle"][0])]
    return frames


def add_blink(idle: Image.Image) -> Image.Image:
    """只改头部：把眼睛改成闭合，其余像素保持原样。"""
    w, h = idle.size
    head = idle.crop((0, 0, w, int(h * 0.42)))
    gh = int(round(576 * head.height / head.width / 8) * 8)
    closed = img2img(head, extra="closed eyes, sleepy, eyes shut, same face, same hair",
                     strength=0.45, steps=24, seed=777, size=(576, gh))
    closed = closed.resize(head.size)
    out = idle.copy()
    blend = Image.new("L", head.size, 255)
    d = np.asarray(blend).copy()
    d[-24:, :] = np.linspace(255, 0, 24)[:, None]
    out.paste(closed, (0, 0), Image.fromarray(d))
    return out
