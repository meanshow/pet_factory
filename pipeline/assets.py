"""动作帧 → 桌宠资产（统一画布、脚底对齐、按躯干重心对齐）+ meta.json。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.matting import extract_subject

HEIGHT = 640        # 贴图高度
PAD = 8             # 画布四周留白
BOTTOM = 6          # 脚底留白


def _alpha(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGBA"))[:, :, 3].astype(np.float32) / 255.0


def _torso_x(img: Image.Image) -> float:
    """躯干重心（0.30~0.55 高度带 alpha 重心），用于跨姿势对齐。"""
    a = _alpha(img)
    h, w = a.shape
    band = a[int(h * 0.30):int(h * 0.55)]
    weights = band.sum(0)
    if weights.sum() <= 0:
        return w / 2
    return float((weights * np.arange(w)).sum() / weights.sum())


def build_pet(frames: dict[str, list[Image.Image]], pet_id: str, out_root: Path,
              fps: dict[str, float] | None = None,
              place: dict[str, float] | None = None) -> Path:
    """frames: {action: [RGB 白底图]}；输出 data/pets/<id>/{frames/*.png, meta.json}

    place: 可选的逐帧高度系数，键为 "action:idx"，值 0~1（默认 1.0）。
           用来做跳跃腾空（0.90）或下蹲压扁（0.97），脚底基线保持一致。
    """
    fps = fps or {}
    place = place or {}
    # 1. 抠图
    alpha_frames: list[tuple[str, int, Image.Image]] = []
    for action, imgs in frames.items():
        for i, im in enumerate(imgs):
            alpha_frames.append((action, i, extract_subject(im)))

    # 2. 统一高度（支持逐帧高度系数）
    scaled = {}
    max_w = 0
    for action, i, im in alpha_frames:
        h = max(1, round(HEIGHT * place.get(f"{action}:{i}", 1.0)))
        w = max(1, round(im.width * h / im.height))
        im = im.resize((w, h), Image.LANCZOS)
        scaled.setdefault(action, []).append(im)
        max_w = max(max_w, w)

    cw = max_w + PAD * 2
    ch = HEIGHT + BOTTOM + PAD
    out = out_root / pet_id
    (out / "frames").mkdir(parents=True, exist_ok=True)

    meta_actions = {}
    for action, imgs in scaled.items():
        names = []
        for i, im in enumerate(imgs):
            x = (cw - im.width) // 2   # 按包围盒居中，姿势差异也不至于被裁掉
            canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            canvas.alpha_composite(im, (x, ch - BOTTOM - im.height))
            name = f"{action}_{i}.png"
            canvas.save(out / "frames" / name)
            names.append(name)
        meta_actions[action] = {
            "frames": names,
            "fps": fps.get(action, 6 if action == "idle" else 10),
            "loop": action in ("idle", "sleep", "drag"),
        }

    meta = {
        "id": pet_id,
        "canvas": [cw, ch],
        "actions": meta_actions,
        "anchors": {"head": [0.5, 0.18], "body": [0.5, 0.42], "feet": [0.5, 0.95]},
        "default": "idle" if "idle" in meta_actions else next(iter(meta_actions)),
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
