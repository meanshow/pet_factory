"""用 OpenPose 的 stand 骨架强制出"手臂垂下、与躯干分离"的锚帧。

    python tools/gen_stand_cnet.py --ref data/_cache/exusiai5/new_stand_91.png --out data/_cache/stand_cnet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from pipeline.cnet import gen

PROMPT = ("chibi, full body, solo, standing, arms down at sides, hands away from body, "
          "simple white background, clean lineart, best quality")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ips", default="0.82,0.88,0.92")
    ap.add_argument("--seeds", default="11,91")
    ap.add_argument("--cnet", type=float, default=1.0)
    a = ap.parse_args()

    ref = Image.open(a.ref).convert("RGB")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ips = [float(x) for x in a.ips.split(",")]
    seeds = [int(x) for x in a.seeds.split(",")]
    n = 0
    for ip in ips:
        for s in seeds:
            im = gen(ref, "stand", PROMPT, ip=ip, cnet=a.cnet, seed=s, steps=28)
            im.save(out / f"ip{int(ip*100):03d}_s{s}.png")
            print("saved", f"ip{int(ip*100):03d}_s{s}", flush=True)
            n += 1
    print("total", n)
