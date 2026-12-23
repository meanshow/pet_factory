"""把 idle 折叠成单帧：只保留一张站立图，呼吸交给播放器的伸缩/浮动变换。

    python tools/fold_idle.py --pet data/pets/exusiai6 --keep 3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pet", required=True)
    ap.add_argument("--keep", type=int, default=3, help="保留哪一帧作站立（默认 idle_3）")
    a = ap.parse_args()

    d = Path(a.pet)
    meta_path = d / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    act = meta["actions"]["idle"]
    frames = act["frames"]
    if len(frames) <= 1:
        print("已经是单帧 idle，跳过")
        return

    keep = frames[min(a.keep, len(frames) - 1)]
    src = d / "frames" / keep
    dst = d / "frames" / "idle_0.png"
    if src.name != dst.name:
        if dst.exists():
            dst.unlink()
        src.rename(dst)
    for f in frames:
        p = d / "frames" / f
        if p.exists() and p.name != "idle_0.png":
            p.unlink()

    act["frames"] = ["idle_0.png"]
    act["loop"] = True
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{d.name}: idle 折叠为 1 帧（原 {len(frames)} 帧），保留 {keep} → idle_0.png")


if __name__ == "__main__":
    main()
