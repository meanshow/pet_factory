"""生成适配骨架驱动的 A-pose 锚帧：手臂离开躯干、双腿分开、手掌张开。

    python tools/gen_apose.py --ref data/_cache/exusiai5/new_stand_91.png --out data/_cache/apose --n 6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

import pipeline.generate as G

POSE = ("arms hanging straight down at sides, hands at hip level, arms along the body, "
        "visible gap between arms and torso, legs slightly apart, feet apart, "
        "standing upright, front view, full body")

POSE_NEG = (", raised arms, arms up, arms over head, hands on head, waving, hands clasped, "
            "hands together, hands in front of body, hands hidden, arms crossed, action pose, "
            "dynamic pose, weapon, grey background, gradient background, drop shadow")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--ip", type=float, default=0.62)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--seed", type=int, default=20261206)
    a = ap.parse_args()

    G.NEGATIVE = G.NEGATIVE + POSE_NEG
    ref = Image.open(a.ref).convert("RGB")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    imgs = G.candidates(ref, extra=POSE, n=a.n, steps=a.steps, ip_scale=a.ip, base_seed=a.seed)
    for i, im in enumerate(imgs):
        im.save(out / f"cand_{i}.png")
    print("saved", len(imgs), "->", out)
