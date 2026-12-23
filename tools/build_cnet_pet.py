"""骨架驱动的一体化出帧：同一张 Q 版定稿 + 14 个骨架模板 → 全套动作帧 → 桌宠资产。

    python tools/build_cnet_pet.py --ref data/_cache/exusiai/v2_idle_0.png --id exusiai5

姿态由 OpenPose 骨架决定，身份/服装由 IP-Adapter(1.0) 锁定：
  - 同一动作内只差骨架角度 → 不会出现"左手帧/右手帧"、不会换装
  - 换任何角色图都一样跑，属于通用流程
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image, ImageFilter

from config import DATA
from pipeline.assets import build_pet
from pipeline.cnet import gen
from pipeline.generate import img2img

FPS = {"idle": 3, "blink": 12, "wave": 5, "hop": 8, "sleep": 2, "drag": 4}
PLACE = {"hop:0": 0.94, "hop:1": 0.88, "hop:2": 0.99}

SPEC = {
    "idle": [("idle_a", 11), ("idle_b", 12), ("idle_c", 13), ("idle_d", 14), ("idle_c", 15), ("idle_b", 16)],
    "wave": [("wave_up", 21), ("wave_mid", 22), ("wave_low", 23)],
    "hop": [("hop_crouch", 31), ("hop_air", 32), ("hop_land", 33)],
    "sleep": [("sleep", 41), ("sleep_b", 42)],
    "drag": [("drag", 51)],
}


def face_ok(im: Image.Image) -> bool:
    """脸有没有被头发糊住：头区（上 42%）里肤色像素占比要够。"""
    w, h = im.size
    head = np.asarray(im.crop((int(w * 0.2), int(h * 0.05), int(w * 0.8), int(h * 0.42))
                              ).convert("RGB")).astype(np.int16)
    r, g, b = head[:, :, 0], head[:, :, 1], head[:, :, 2]
    skin = (r > 200) & (g > 140) & (b > 110) & (r > g) & (g > b)
    return float(skin.mean()) > 0.012


def bg_clean(im: Image.Image, thr_std: float = 12.0, thr_mean: float = 225.0) -> bool:
    """抠图友好度门槛：边框一圈要接近纯白且均匀，否则会留下披风/阴影残影。"""
    a = np.asarray(im.convert("RGB")).astype(np.float32)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    return float(border.mean()) >= thr_mean and float(border.std()) <= thr_std


def pick(ref: Image.Image, pose: str, tag: str, seeds: list[int], ip: float, cnet: float) -> Image.Image:
    """同姿势多出几版，优先选"脸在 + 背景干净"的，再按 与定稿相似度 择优。"""
    from pipeline.scoring import embed, score

    be = embed(ref)
    best, best_v = None, -1.0
    for s in seeds:
        im = gen(ref, pose, tag, ip=ip, cnet=cnet, seed=s)
        if not face_ok(im) or not bg_clean(im):
            continue
        v = score(ref, im, be)["total"]
        if v > best_v:
            best, best_v = im, v
    if best is None:                      # 都没脸/背景都不干净就退回最后一版，至少不崩流程
        best = gen(ref, pose, tag, ip=ip, cnet=cnet, seed=seeds[-1])
    return best


def eye_band_mask(size: tuple[int, int]) -> Image.Image:
    """只取"眼睛横带"的羽化蒙版：整块头贴回会留下方块缝，也会把发型/肤色带歪。"""
    w, h = size
    m = Image.new("L", size, 0)
    m.paste(255, (int(w * 0.26), int(h * 0.16), int(w * 0.74), int(h * 0.33)))
    return m.filter(ImageFilter.GaussianBlur(radius=max(2, int(w * 0.03))))


def blink_pair(idle0: Image.Image, tag: str) -> list[Image.Image]:
    """眨眼/闭眼：只重画头部，再按眼带蒙版贴回。

    两个坑：① 重绘尺寸必须和头部裁剪同比例，否则眼位整体错开；② 整头贴回会留方块缝。
    """
    w, h = idle0.size
    hh = int(h * 0.42)
    head = idle0.crop((0, 0, w, hh)).resize((512, 320), Image.LANCZOS)
    closed = img2img(head, extra=f"{tag}, eyes closed, eyes shut, blinking, same face, same hair",
                     strength=0.62, steps=24, seed=999, size=(512, 320)).resize((w, hh), Image.LANCZOS)
    full = idle0.copy()
    full.paste(closed, (0, 0))
    mask = eye_band_mask((w, h))
    shut = Image.composite(full, idle0, mask)
    return [Image.composite(Image.blend(idle0, shut, 0.6), idle0, mask), shut]


def blend_half(a: Image.Image, b: Image.Image) -> Image.Image:
    w, h = a.size
    head_a, head_b = a.crop((0, 0, w, int(h * 0.42))), b.crop((0, 0, w, int(h * 0.42)))
    m = np.full((head_a.height, w), 255, np.uint8)
    m[-20:, :] = np.linspace(255, 0, 20)[:, None].astype(np.uint8)
    m = (m.astype(np.float32) * 0.5).astype(np.uint8)
    out = a.copy()
    out.paste(Image.composite(head_b, head_a, Image.fromarray(m)), (0, 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="Q 版定稿（RGB 白底）")
    ap.add_argument("--id", required=True)
    ap.add_argument("--tags", default="", help="角色标签，如 'light red hair, black jacket, white pants, amber eyes'")
    ap.add_argument("--ip", type=float, default=0.9)
    ap.add_argument("--cnet", type=float, default=0.75)
    a = ap.parse_args()

    t0 = time.time()
    ref = Image.open(a.ref).convert("RGB")
    tag = ("chibi, full body, solo, simple white background, clean lineart, best quality, "
           + (a.tags or ""))
    cache = DATA / "_cache" / a.id
    cache.mkdir(parents=True, exist_ok=True)
    ref.save(cache / "ref.png")

    frames: dict[str, list[Image.Image]] = {}
    for act, items in SPEC.items():
        frames[act] = []
        for pose, seed in items:
            im = pick(ref, pose, tag, [seed, seed + 100], a.ip, a.cnet)
            frames[act].append(im)
            im.save(cache / f"{act}_{pose}.png")
        print(f"[{act}] {len(items)} 帧  {time.time() - t0:.1f}s", flush=True)

    frames["blink"] = blink_pair(frames["idle"][0], tag)
    print(f"[blink] 2 帧  {time.time() - t0:.1f}s", flush=True)

    out = build_pet(frames, a.id, DATA / "pets", fps=FPS, place=PLACE)
    print(f"[done] {out}  总耗时 {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
