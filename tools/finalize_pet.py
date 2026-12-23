"""把一个"原始出图宠物"整理成最终形态（把这几轮踩坑结论固化成流程）。

做四件事：
1. idle 折成单帧（多帧 idle 会因为每帧构图略有差异而抖），呼吸交给播放器程序形变。
2. sleep 折成单帧 + 自动闭嘴（`pipeline.mouthfix`，不写死坐标）+ 更慢更深的呼吸。
3. wave 改成"一张抬手帧 + 以脚底为支点摆动 10 帧"，保证不换手换衣。
4. 给需要在帧间硬切的动作关掉叠化（wave / sleep），避免错位双影。

用法：
    python tools/finalize_pet.py --pet data/pets/green_pet
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from pipeline.mouthfix import close_mouth
from pipeline.sway import sway


def finalize(pet: Path, skip_mouth: bool = False, mouth: tuple | None = None) -> None:
    meta_path = pet / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    acts = meta["actions"]
    fd = pet / "frames"
    canvas = tuple(meta["canvas"])
    anchor = tuple(meta.get("anchors", {}).get("feet", [0.5, 0.95]))

    # 1) idle → 单帧
    if len(acts.get("idle", {}).get("frames", [])) > 1:
        keep = acts["idle"]["frames"][0]
        acts["idle"]["frames"] = [keep]
        acts["idle"]["fps"] = 3
        acts["idle"]["loop"] = True
        acts["idle"].pop("fade", None)
        print("idle → 单帧", keep, flush=True)

    # 2) sleep → 单帧 + 自动闭嘴
    sl = acts.get("sleep", {})
    if sl.get("frames"):
        src = fd / sl["frames"][0]
        im = Image.open(src).convert("RGBA")
        bb = im.split()[3].getbbox()
        body = im.crop(bb).convert("RGB")
        if skip_mouth:
            fixed, mouth_box = body, None
        else:
            fixed, mouth_box = close_mouth(body, mouth)
        full = Image.new("RGBA", im.size, (0, 0, 0, 0))
        full.paste(fixed.convert("RGBA"), bb)
        full.putalpha(im.split()[3])
        out = fd / "sleep_0.png"
        full.save(out)
        sl["frames"] = ["sleep_0.png"]
        sl["fps"] = max(2, float(sl.get("fps", 2)))
        sl["loop"] = True
        sl["fade"] = False
        sl["breath_period"] = 4.8
        sl["breath_amp"] = 1.15
        print("sleep → 单帧 + 闭嘴", "mouth=" + str(mouth_box), flush=True)

    # 3) wave → 单帧摆动
    wv = acts.get("wave", {})
    if wv.get("frames") and len(wv["frames"]) != 10:
        base = fd / wv["frames"][0]
        frames = sway(Image.open(base).convert("RGBA"), anchor)
        names = []
        for i, im in enumerate(frames):
            n = f"wave_{i}.png"
            im.save(fd / n)
            names.append(n)
        wv["frames"] = names
        wv["fps"] = 10
        wv["loop"] = True
        wv["fade"] = False
        wv.pop("breath_period", None)
        wv.pop("breath_amp", None)
        print("wave → 摆动 10 帧", flush=True)

    # 4) 普通动作：不要继承呼吸覆写
    for name, act in acts.items():
        if name not in ("sleep",):
            act.pop("breath_period", None)
            act.pop("breath_amp", None)

    meta["actions"] = acts
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("meta 已更新", meta_path, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pet", required=True, type=Path)
    ap.add_argument("--skip-mouth", action="store_true", help="不做闭嘴处理（自动检测不可靠时用）")
    ap.add_argument("--mouth", default="", help="手动指定嘴: cx,cy,rx,ry")
    a = ap.parse_args()
    m = None
    if a.mouth:
        m = tuple(int(v) for v in a.mouth.split(","))
    finalize(a.pet, a.skip_mouth, m)
