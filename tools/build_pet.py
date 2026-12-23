"""端到端：一张图 → Q 版候选 → 自动择优 → 动作帧 → 桌宠资产。

    python tools/build_pet.py -i <图片> --id mypet [--n 4] [--steps 26] [--ip 0.65]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from config import DATA
from pipeline import actions as act
from pipeline.assets import build_pet
from pipeline.generate import candidates
from pipeline.preprocess import normalize, silhouette, validate
from pipeline.scoring import embed, score
from pipeline.tags import outfit_tags

FPS = {"idle": 3, "blink": 10, "wave": 8, "hop": 10, "sleep": 3, "drag": 4}


def run(image_path: Path, pet_id: str, n: int = 4, steps: int = 26, ip: float = 0.65, extra: str = ""):
    t0 = time.time()
    img = Image.open(image_path)
    issues = validate(img)
    if issues:
        print("[warn]", "; ".join(issues))
    ref_white, ref_rgba = normalize(img)
    work = DATA / "_cache" / pet_id
    work.mkdir(parents=True, exist_ok=True)
    ref_white.save(work / "ref.png")
    print(f"[1/5] 预处理完成 {time.time() - t0:.1f}s  silhouette={silhouette(ref_rgba)}")

    tags = outfit_tags(ref_white)
    if extra:
        tags = f"{tags}, {extra}"
    print("      tags:", tags)
    cands = candidates(ref_white, extra=tags, n=n, steps=steps, ip_scale=ip)
    ref_e = embed(ref_white)
    scores, best_i = [], 0
    for i, c in enumerate(cands):
        s = score(ref_white, c, ref_e)
        scores.append(s)
        c.save(work / f"cand_{i}.png")
        if s["total"] > scores[best_i]["total"]:
            best_i = i
        print(f"      cand{i}: clip={s['clip']:.3f} color={s['color']:.3f} "
              f"chibi={s['chibi']:.3f} total={s['total']:.3f}")
    (work / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    best = cands[best_i]
    best.save(work / "best_chibi.png")
    print(f"[2/5] Q 版候选 {len(cands)} 张，选中 cand{best_i}  {time.time() - t0:.1f}s")

    frames = act.make_actions(best, n=n, extra=extra)
    print(f"[3/5] 动作帧：{ {k: len(v) for k, v in frames.items()} }  {time.time() - t0:.1f}s")

    for k, v in frames.items():
        for i, im in enumerate(v):
            im.save(work / f"act_{k}_{i}.png")
    print(f"[4/5] 补帧完成  {time.time() - t0:.1f}s")

    out = build_pet(frames, pet_id, DATA / "pets", fps=FPS)
    print(f"[5/5] 资产输出 {out}  总耗时 {time.time() - t0:.1f}s")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--image", required=True, type=Path)
    ap.add_argument("--id", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--steps", type=int, default=26)
    ap.add_argument("--ip", type=float, default=0.65)
    ap.add_argument("--extra", default="", help="补充提示词，如 'amber eyes, gold eyes'")
    a = ap.parse_args()
    run(a.image, a.id, a.n, a.steps, a.ip, a.extra)

