"""重建动作帧：每个动作只出"锚帧"（一张），其余帧从锚帧低强度派生，保证同一动作内一致。

    python tools/rebuild_actions.py --src exusiai --id exusiai3 --extra "amber eyes, gold eyes"

关键点：
  - 锚帧从 idle 定稿派生（服装/发型锁死），不再各画一遍
  - 派生帧 strength 0.35~0.45：只动局部姿势，不动服装
  - 每帧做镜像判定：翻转后与锚帧更重合就翻回来，杜绝"左手帧/右手帧"混用
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image, ImageOps

from config import DATA
from pipeline.assets import build_pet
from pipeline.generate import STYLE, img2img
from pipeline.tags import outfit_tags

FPS = {"idle": 3, "blink": 12, "wave": 5, "hop": 8, "sleep": 3, "drag": 4}
PLACE = {"hop:0": 0.97, "hop:1": 0.90, "hop:2": 0.995}


def alpha(im: Image.Image) -> np.ndarray:
    a = np.asarray(im.convert("RGBA"))[:, :, 3]
    return a > 24


def iou(a: Image.Image, b: Image.Image) -> float:
    ma, mb = alpha(a), alpha(b)
    u = np.logical_or(ma, mb).sum()
    return float(np.logical_and(ma, mb).sum() / u) if u else 0.0


def mirror_to_anchor(im: Image.Image, anchor: Image.Image, tag: str) -> Image.Image:
    """候选若翻转后更像锚帧，说明左右手反了，翻回来。"""
    flipped = ImageOps.mirror(im)
    i_raw, i_flip = iou(im, anchor), iou(flipped, anchor)
    if i_flip > i_raw + 0.02:
        print(f"      [{tag}] 镜像校正 {i_raw:.2f} -> {i_flip:.2f}", flush=True)
        return flipped
    return im


def variant(anchor: Image.Image, tags: str, pose: str, strength: float, seed: int) -> Image.Image:
    return img2img(anchor, extra=f"{tags}, {pose}", strength=strength,
                   steps=24, ip_scale=0.9, seed=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--extra", default="")
    a = ap.parse_args()

    cache = DATA / "_cache" / a.src
    base = Image.open(cache / "best_chibi.png").convert("RGB")
    tags = outfit_tags(base)
    if a.extra:
        tags = f"{tags}, {a.extra}"
    old = {p.stem: Image.open(p).convert("RGB") for p in cache.glob("v2_*.png")}
    print(f"tags={tags}\n复用: {sorted(k for k in old if not k.startswith('v2_wave'))}", flush=True)

    frames: dict[str, list[Image.Image]] = {}

    # idle / sleep / blink / drag 沿用已验证一致的帧
    frames["idle"] = [old[f"v2_idle_{i}"] for i in range(6)]
    frames["sleep"] = [old["v2_sleep_0"], old["v2_sleep_1"]]
    frames["blink"] = [old["v2_blink_0"], old["act_blink_0"] if "act_blink_0" in old else old["v2_blink_1"]]
    frames["drag"] = [old["act_drag_0"] if "act_drag_0" in old else old["v2_drag_0"]]

    # ---- wave：锚帧从 idle 派生（服装锁死），抬右手 ----
    anchor = variant(base, tags, "raising her right hand, waving with one hand, open palm up, "
                                 "arm bent at shoulder height, happy smile", strength=0.55, seed=101)
    anchor.save(cache / "v3_wave_anchor.png")
    frames["wave"] = [
        variant(anchor, tags, "hand held a little lower, wrist relaxed", 0.34, seed=102),
        anchor,
        variant(anchor, tags, "hand waving to the side, palm tilted outward", 0.34, seed=103),
    ]
    frames["wave"] = [mirror_to_anchor(f, anchor, f"wave{i}") for i, f in enumerate(frames["wave"])]
    print(f"[wave] 3 帧  内部 IoU={[round(iou(anchor, f), 2) for f in frames['wave']]}", flush=True)

    # ---- hop：锚帧 = 腾空，蹲/落从它派生（同服装同比例） ----
    anchor = variant(base, tags, "jumping in the air, both arms up, knees bent, body slightly lifted, "
                                 "excited open mouth", strength=0.6, seed=104)
    anchor.save(cache / "v3_hop_anchor.png")
    frames["hop"] = [
        variant(anchor, tags, "landing from a jump, knees bent, arms coming down", 0.4, seed=105),
        anchor,
        variant(anchor, tags, "just after landing, slight squat, arms out for balance", 0.4, seed=106),
    ]
    frames["hop"] = [mirror_to_anchor(f, anchor, f"hop{i}") for i, f in enumerate(frames["hop"])]
    print(f"[hop] 3 帧  内部 IoU={[round(iou(anchor, f), 2) for f in frames['hop']]}", flush=True)

    for k, v in frames.items():
        for i, im in enumerate(v):
            im.save(cache / f"v3_{k}_{i}.png")

    out = build_pet(frames, a.id, DATA / "pets", fps=FPS, place=PLACE)
    print(f"[done] {out}", flush=True)


if __name__ == "__main__":
    main()
