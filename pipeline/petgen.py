"""任意立绘 → Q 版候选（两种模式）。

    cnet : chibi 底模 + OpenPose 站立骨架 + IP-Adapter。骨架把手臂压到身侧、与躯干分离，
           摆动/跳跃不会糊成一片；是生成锚帧的推荐档。
    ip   : chibi 底模 + IP-Adapter（无骨架约束），姿态自由，速度略快。

    from pipeline.petgen import generate_candidates, matte_full
    cands = generate_candidates("input.png", work_dir, n=4)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.matting import largest_component, matte, refine_alpha
from pipeline.preprocess import normalize, validate
from pipeline.tags import outfit_tags

STYLE_CNET = ("chibi, full body, solo, standing, arms down at sides, hands away from body, "
              "simple white background, clean lineart, best quality")
SEEDS = (11, 91, 137, 231, 333, 555, 707, 919)


def prepare(image_path: Path | str, work_dir: Path | str):
    """校验 + 抠图归一化 + 自动发色标签。返回 dict。"""
    image_path = Path(image_path)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    img = Image.open(image_path)
    issues = validate(img)
    ref_white, ref_rgba = normalize(img)
    ref_white.save(work_dir / "ref_white.png")
    ref_rgba.save(work_dir / "ref_rgba.png")
    tags = outfit_tags(ref_white)
    return {"ref_white": ref_white, "ref_rgba": ref_rgba, "tags": tags, "issues": issues}


def generate_candidates(image_path: Path | str, work_dir: Path | str, n: int = 4,
                        extra: str = "", mode: str = "cnet", steps: int = 28,
                        progress=None) -> list[dict]:
    """出 n 张 Q 版候选。返回 [{path, score, seed}]（文件落在 work_dir/cand_i.png）。"""
    work_dir = Path(work_dir)
    info = prepare(image_path, work_dir)
    ref_white, tags, issues = info["ref_white"], info["tags"], info["issues"]
    if progress:
        if issues:
            progress("[提示] " + "；".join(issues))
        progress(f"参考图预处理完成，自动标签：{tags or '（无）'}")

    extra = (extra or "").strip().strip(",")
    cands: list[Image.Image] = []
    if mode == "ip":
        from pipeline.generate import candidates
        prompt_extra = ", ".join(x for x in (tags, extra) if x)
        if progress:
            progress(f"IP-Adapter 模式出图 {n} 张（steps={steps}）…")
        cands = candidates(ref_white, extra=prompt_extra, n=n, steps=steps, ip_scale=0.68)
        seeds = [20261130 + i * 7919 for i in range(n)]
    else:
        from pipeline.cnet import gen
        prompt = ", ".join(x for x in (STYLE_CNET, tags, extra) if x)
        if progress:
            progress(f"站立骨架模式出图 {n} 张（steps={steps}）…")
        for i in range(n):
            if progress:
                progress(f"  生成候选 {i + 1}/{n} …")
            cands.append(gen(ref_white, "stand", prompt, ip=0.88, cnet=0.95,
                             seed=SEEDS[i % len(SEEDS)], steps=steps))
        seeds = [SEEDS[i % len(SEEDS)] for i in range(n)]

    scores = []
    try:
        from pipeline.scoring import embed, score
        ref_e = embed(ref_white)
        for c in cands:
            try:
                scores.append(score(ref_white, c, ref_e))
            except Exception:
                scores.append(None)
    except Exception:
        scores = [None] * len(cands)

    out = []
    for i, (c, s) in enumerate(zip(cands, scores)):
        p = work_dir / f"cand_{i}.png"
        c.save(p)
        out.append({"path": str(p), "score": s, "seed": seeds[i]})
    meta = {
        "source": str(image_path),
        "tags": tags,
        "issues": issues,
        "mode": mode,
        "extra": extra,
        "candidates": out,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (work_dir / "gen_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    if progress:
        progress(f"候选生成完成：{len(out)} 张")
    return out


def matte_full(img: Image.Image) -> Image.Image:
    """抠出完整画幅（不裁切）的 RGBA：眼睛框选坐标与候选图一一对应。"""
    img = img.convert("RGBA")
    a = np.asarray(img)[:, :, 3].astype(np.float32) / 255.0
    if a.min() > 0.9:
        a = matte(img)
        a = largest_component(a).astype(np.float32)
        a = refine_alpha(a)
    arr = np.asarray(img).copy()
    arr[:, :, 3] = (a * 255).astype(np.uint8)
    return Image.fromarray(arr)