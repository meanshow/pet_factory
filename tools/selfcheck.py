"""自检与资产校验。用于「这套东西在我机器上是好的吗」。

    python tools/selfcheck.py                 # 环境 + 模型 + 资产 全查
    python tools/selfcheck.py --env            # 只查环境
    python tools/selfcheck.py --pet data/pets/mypet   # 只查某只宠物
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OK, BAD, WARN = "[ OK ]", "[FAIL]", "[WARN]"


def _line(status: str, msg: str):
    print(f"{status} {msg}")


def check_env() -> int:
    fails = 0
    _line(OK, f"Python {sys.version.split()[0]}（需要 3.11）")
    try:
        import torch
        ok = torch.cuda.is_available()
        _line(OK if ok else WARN, f"torch {torch.__version__} CUDA={ok}"
                                 + (f" {torch.cuda.get_device_name(0)}" if ok else "（无 GPU 时只能慢速跑）"))
        if not ok:
            fails += 1
    except Exception as e:
        _line(BAD, f"torch 导入失败：{e}")
        fails += 1

    for mod, want in [("diffusers", "0.31"), ("transformers", "4.46"), ("huggingface_hub", "0.26")]:
        try:
            m = __import__(mod)
            ver = m.__version__
            bad = not ver.startswith(want)
            _line(BAD if bad else OK, f"{mod} {ver}（期望 {want}.x）")
            fails += bad
        except Exception as e:
            _line(BAD, f"{mod} 导入失败：{e}")
            fails += 1

    for mod in ("onnxruntime", "PyQt6.QtWidgets"):
        try:
            __import__(mod)
            _line(OK, f"{mod} 可用")
        except Exception as e:
            _line(BAD, f"{mod} 导入失败：{e}")
            fails += 1
    return fails


MODEL_SPECS = [
    ("models/lora/chibi_pxol.safetensors", 1900),
    ("models/ip-adapter/ip-adapter_sd15.safetensors", 40),
    ("models/ip-adapter/image_encoder/model.safetensors", 2400),
    ("models/isnet-anime.onnx", 150),
]


def check_models() -> int:
    from config import ROOT

    fails = 0
    for rel, min_mb in MODEL_SPECS:
        p = ROOT / rel
        if not p.exists():
            _line(BAD, f"缺模型 {rel}")
            fails += 1
            continue
        mb = p.stat().st_size / 1024 ** 2
        if mb < min_mb:
            _line(BAD, f"{rel} 只有 {mb:.0f}MB，疑似没下完（应 ≥{min_mb}MB）")
            fails += 1
        else:
            _line(OK, f"{rel} {mb:.0f}MB")
    return fails


def _lab(rgb) -> "object":
    from pipeline.colorfix import rgb_to_lab
    import numpy as np

    return rgb_to_lab(np.asarray(rgb, dtype=np.uint8)[None, None, :])[0, 0]


def check_pet(pet_dir: Path) -> int:
    from PIL import Image
    import numpy as np

    fails, warns = 0, 0
    if not (pet_dir / "meta.json").exists():
        _line(BAD, f"{pet_dir} 没有 meta.json")
        return 1, 0
    meta = json.loads((pet_dir / "meta.json").read_text(encoding="utf-8"))
    cw, ch = meta["canvas"]
    _line(OK, f"{pet_dir.name}: canvas={cw}x{ch}, actions={list(meta['actions'])}")

    bottoms = []
    cloth = []
    for action, cfg in meta["actions"].items():
        for f in cfg["frames"]:
            p = pet_dir / "frames" / f
            if not p.exists():
                _line(BAD, f"缺帧 {action}/{f}")
                fails += 1
                continue
            im = Image.open(p)
            if im.size != (cw, ch):
                _line(BAD, f"{f} 尺寸 {im.size} 与 canvas 不一致")
                fails += 1
            if im.mode != "RGBA":
                _line(BAD, f"{f} 不是 RGBA，桌宠会带底色")
                fails += 1
            a = np.asarray(im)[:, :, 3]
            if (a > 40).mean() < 0.02:
                _line(BAD, f"{f} 几乎没有不透明像素")
                fails += 1
            rows = np.where((a > 40).any(1))[0]
            # 腾空动作（如 hop）的帧本来就不该与站立脚底对齐
            if cfg.get("grounded", True):
                bottoms.append(int(rows.max()))
            rgba = np.asarray(im)
            band = rgba[int(ch * 0.55):int(ch * 0.72), int(cw * 0.30):int(cw * 0.70)]
            px = band[band[:, :, 3] > 128][:, :3]
            if len(px) > 200:
                cloth.append((f, _lab(px.mean(0).round())))

    if bottoms:
        span = max(bottoms) - min(bottoms)
        _line(OK if span <= 4 else WARN, f"帧基线对齐：脚底行差 {span}px（≤4px 视为对齐）")
        warns += span > 4

    if len(cloth) > 1:
        ref_name, ref_lab = cloth[0]
        arr = np.array([c[1] for c in cloth])
        de = np.sqrt(((arr - ref_lab) ** 2).sum(1))
        worst = cloth[int(de.argmax())][0]
        _line(OK if de.max() < 12 else WARN,
              f"服装配色一致性：最大 ΔE={de.max():.1f}（{worst}），ΔE>12 说明有明显漂色")
        warns += de.max() >= 12

    _line(OK if not fails else BAD, f"{pet_dir.name} 资产校验：{fails} 个错误 / {warns} 个警告")
    return fails, warns


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", action="store_true")
    ap.add_argument("--models", action="store_true")
    ap.add_argument("--pet", default="data/pets/mypet")
    a = ap.parse_args()

    only = a.env or a.models
    total = warns = 0
    if not only:
        print("== 环境 ==")
    if a.env or not only:
        total += check_env()
    if a.models or not only:
        print("== 模型 ==")
        total += check_models()
    if not only:
        print("== 资产 ==")
        f, w = check_pet(Path(a.pet))
        total += f
        warns += w
    verdict = "全部通过" if total == 0 and warns == 0 else (
        f"{total} 项错误 / {warns} 项警告" if total or warns else "全部通过")
    print(f"\n结果：{verdict}")
    return 0 if total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
