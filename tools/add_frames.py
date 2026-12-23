"""P0 补帧：把已有 Q 版定稿扩成更密的关键帧（idle 6 / hop 3 / wave 3 / sleep 2 / blink 2）。

    python tools/add_frames.py --src exusiai --id exusiai2 [--extra "amber eyes, gold eyes"]

沿用 data/_cache/<src>/best_chibi.png 作为身份基准，只新增缺的帧，已有的单帧直接复用。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from config import DATA
from pipeline.assets import build_pet
from pipeline.generate import STYLE, candidates, img2img
from pipeline.scoring import embed, score
from pipeline.tags import outfit_tags

FPS = {"idle": 3, "blink": 12, "wave": 6, "hop": 8, "sleep": 3, "drag": 4}
# 逐帧高度系数：跳跃腾空抬脚、下蹲压扁，脚底基线不变
PLACE = {"hop:0": 0.97, "hop:1": 0.90, "hop:2": 0.995}


def best_pose(base: Image.Image, tags: str, pose: str, n: int = 2, ip: float = 0.8) -> Image.Image:
    """按姿势出 n 张，取与定稿最像的一张（clip + 颜色 + chibi 三项加权）。"""
    extra = f"{tags}, {pose}, {STYLE}"
    cands = candidates(base, extra=extra, n=n, steps=24, ip_scale=ip, prompt_style=False)
    be = embed(base)
    sc = [score(base, c, be) for c in cands]
    for i, s in enumerate(sc):
        print(f"      [{pose[:18]:18s}] cand{i} clip={s['clip']:.3f} "
              f"color={s['color']:.3f} chibi={s['chibi']:.3f}", flush=True)
    return cands[int(np.argmax([s["total"] for s in sc]))]


def blend_head(a: Image.Image, b: Image.Image, k: float) -> Image.Image:
    """把 b 的头部按 k 权重混回 a（用于半闭眼帧），底部 24px 羽化过渡。"""
    w, h = a.size
    head_a = a.crop((0, 0, w, int(h * 0.42)))
    head_b = b.crop((0, 0, w, int(h * 0.42)))
    m = np.full((head_a.height, w), 255, np.uint8)
    m[-24:, :] = np.linspace(255, 0, 24)[:, None].astype(np.uint8)
    m = (m.astype(np.float32) * k).astype(np.uint8)
    out = a.copy()
    out.paste(Image.composite(head_b, head_a, Image.fromarray(m)), (0, 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="已有宠物/缓存 id（读 best_chibi.png 与 act_*.png）")
    ap.add_argument("--id", required=True, help="输出宠物 id")
    ap.add_argument("--extra", default="")
    a = ap.parse_args()

    t0 = time.time()
    cache = DATA / "_cache" / a.src
    base = Image.open(cache / "best_chibi.png").convert("RGB")
    tags = outfit_tags(base)
    if a.extra:
        tags = f"{tags}, {a.extra}"
    old = {p.stem: Image.open(p).convert("RGB") for p in cache.glob("act_*.png")}
    print(f"base={base.size} tags={tags}\n复用已有帧: {sorted(old)}", flush=True)

    # ---- idle：6 帧呼吸循环（重心左右微移 + 吸/呼） ----
    idle_a = base
    idle_b = img2img(base, extra=f"{tags}, slight weight shift, relaxed shoulders, breathing out",
                     strength=0.26, ip_scale=0.9, seed=42)
    idle_c = img2img(base, extra=f"{tags}, chest lifted, breathing in, tiny upward stretch",
                     strength=0.16, ip_scale=0.92, seed=43)
    idle_d = img2img(base, extra=f"{tags}, slight weight shift the other way, calm expression",
                     strength=0.28, ip_scale=0.9, seed=44)
    frames = {"idle": [idle_a, idle_b, idle_c, idle_d, idle_c, idle_b]}
    print(f"[idle] 6 帧  {time.time() - t0:.1f}s", flush=True)

    # ---- hop：蹲 → 腾空 → 落地 ----
    crouch = best_pose(base, tags, "crouching slightly, knees bent, ready to jump, arms down")
    air = old.get("act_hop_0") or best_pose(base, tags, "jumping in the air, both arms up, knees bent")
    land = best_pose(base, tags, "landing after a jump, slight squat, knees bent, arms slightly out, happy")
    frames["hop"] = [crouch, air, land]
    print(f"[hop] 3 帧  {time.time() - t0:.1f}s", flush=True)

    # ---- wave：抬手 → 侧摆 → 抬手 ----
    up = old.get("act_wave_0") or best_pose(base, tags, "waving one hand up, arm raised, happy smile")
    out = best_pose(base, tags, "waving hand, arm extended to the side, open palm, big smile")
    frames["wave"] = [up, out, up]

    # ---- sleep：2 帧呼吸 ----
    s0 = old.get("act_sleep_0") or best_pose(base, tags, "eyes closed, sleeping while standing")
    s1 = img2img(s0, extra=f"{tags}, breathing deeply, chest rising, eyes closed, head a little lower",
                 strength=0.22, ip_scale=0.92, seed=45)
    frames["sleep"] = [s0, s1]

    # ---- blink：半闭 → 全闭 ----
    full = old.get("act_blink_0") or blend_head(base, base, 0.0)
    frames["blink"] = [blend_head(base, full, 0.5), full]

    # ---- drag：沿用单帧 ----
    frames["drag"] = [old.get("act_drag_0") or base]
    print(f"[wave/sleep/blink/drag] 完成  {time.time() - t0:.1f}s", flush=True)
    print("帧数:", {k: len(v) for k, v in frames.items()}, flush=True)

    for k, v in frames.items():
        for i, im in enumerate(v):
            im.save(cache / f"v2_{k}_{i}.png")

    out = build_pet(frames, a.id, DATA / "pets", fps=FPS, place=PLACE)
    print(f"[done] {out}  总耗时 {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
