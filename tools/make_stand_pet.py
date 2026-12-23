"""用"手臂离体"的新锚帧重建一整套桌宠动作（单锚帧 + 程序化形变，不重出图）。

    python tools/make_stand_pet.py --src D:/animdraw/_work/exusiai2/src.png --id exusiai_stand

与 exusiai6 的区别：锚帧的手臂与躯干分离，sway/hop 摆动时不会把袖子抖成一片，
                    闭眼坐标按新图重测。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

import numpy as np

import pipeline.eyelid as EL
from pipeline.eyelid import close_eyes
from pipeline.hop import hop
from pipeline.mouthfix import erase
from pipeline.sway import sway


def _local_skin(a, cx, cy, rx, ry, alpha_ch):
    """眼周环带的中值色 —— 全局取"亮且不饱和"在纯白脸上会偏亮，留出可见椭圆印。"""
    H, W = a.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    d = (((xx - cx) / (rx * 1.30)) ** 2 + ((yy - cy) / (ry * 1.20)) ** 2)
    ring = (d > 1.05) & (d < 3.0) & (alpha_ch > 128)
    px = a[ring]
    if px.size < 60:
        return np.array([250.0, 246.0, 240.0], dtype=np.float32)
    v = px.max(axis=1)
    mn = px.min(axis=1)
    keep = (v > 120) & ((v - mn) / np.maximum(v, 1) < 0.40)
    use = px[keep] if keep.sum() >= 40 else px
    return np.median(use, axis=0)


EL._skin_around = _local_skin


def _interp_fill(a, eyes):
    """椭圆内按列做上下插值 —— 承接脸部原有的渐变/阴影，不留均匀色椭圆印。"""
    H, W = a.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    for cx, cy, rx, ry in eyes:
        rxx, ryy = rx * 1.30, ry * 1.20
        m = (((xx - cx) / rxx) ** 2 + ((yy - cy) / ryy) ** 2) <= 1.0
        ys, xs = np.where(m)
        if len(xs) == 0:
            continue
        for x in range(xs.min(), xs.max() + 1):
            idx = np.where(m[:, x])[0]
            if len(idx) < 2:
                continue
            y0, y1 = int(idx.min()), int(idx.max())
            up_i, dn_i = y0 - 1, y1 + 1
            for _ in range(8):                      # 避开眼线/睫毛等暗像素
                if up_i > 0 and a[up_i, x].mean() < 170:
                    up_i -= 1
                else:
                    break
            for _ in range(8):
                if dn_i < H - 1 and a[dn_i, x].mean() < 170:
                    dn_i += 1
                else:
                    break
            up_i, dn_i = max(up_i, 0), min(dn_i, H - 1)
            up = a[up_i, x].astype(np.float32)
            dn = a[dn_i, x].astype(np.float32)
            t = (np.arange(y0, y1 + 1) - up_i) / max(1, dn_i - up_i)
            a[y0:y1 + 1, x] = (up[None, :] * (1 - t)[:, None] + dn[None, :] * t[:, None])
    return a.clip(0, 255)

HEIGHT = 640
PAD = 8
BOTTOM = 6


def to_canvas(src: Image.Image) -> tuple[Image.Image, float, int, int]:
    h = HEIGHT
    w = max(1, round(src.width * h / src.height))
    im = src.resize((w, h), Image.LANCZOS)
    cw, ch = w + PAD * 2, h + BOTTOM + PAD
    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    x, y = (cw - w) // 2, ch - BOTTOM - h
    canvas.alpha_composite(im, (x, y))
    return canvas, w / src.width, x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--id", default="exusiai_stand")
    ap.add_argument("--eyes", default="207,120,24,21;261,120,24,21",
                    help="源图坐标系下的 cx,cy,rx,ry")
    ap.add_argument("--out", default="data/pets")
    ap.add_argument("--sleep-png", default=None, help="SD 出的犯困帧（可选）")
    a = ap.parse_args()

    src = Image.open(a.src).convert("RGBA")
    base, sc, ox, oy = to_canvas(src)
    out = Path(a.out) / a.id
    (out / "frames").mkdir(parents=True, exist_ok=True)
    cw, ch = base.size
    print(f"canvas {cw}x{ch}  scale {sc:.3f}")

    acts: dict[str, dict] = {}

    # idle：单帧 + 程序呼吸
    base.save(out / "frames" / "idle_0.png")
    acts["idle"] = {"frames": ["idle_0.png"], "fps": 3, "loop": True,
                    "breath_period": 3.4, "breath_amp": 1.0}

    # wave：一张帧绕脚底 ±6° 摆动 10 帧
    waves = sway(base, anchor=(0.5, 0.985))
    for i, im in enumerate(waves):
        im.save(out / "frames" / f"wave_{i}.png")
    acts["wave"] = {"frames": [f"wave_{i}.png" for i in range(len(waves))],
                    "fps": 10, "loop": True, "fade": False}

    # hop：6 阶段纵向形变
    hops = hop(base)
    for i, im in enumerate(hops):
        im.save(out / "frames" / f"hop_{i}.png")
    acts["hop"] = {"frames": [f"hop_{i}.png" for i in range(len(hops))],
                   "fps": 10, "loop": False, "fade": False, "grounded": False}

    # sleep：垂直插值填平眼窝 + 只保留 close_eyes 画出的眼睑线
    eyes = []
    for part in a.eyes.split(";"):
        if part.strip():
            cx, cy, rx, ry = (int(v) for v in part.split(","))
            eyes.append((round(ox + cx * sc), round(oy + cy * sc),
                         max(4, round(rx * sc)), max(4, round(ry * sc))))
    print("eyes ->", eyes)
    rgb0 = base.convert("RGB")
    if a.sleep_png:                                   # 直接用 SD 出的犯困帧（这张图刘海压眼，几何闭眼会切头发）
        sd = Image.open(a.sleep_png).convert("RGBA").resize(base.size, Image.LANCZOS)
        b0, b1 = base.getchannel("A").getbbox(), sd.getchannel("A").getbbox()
        if b0 and b1:                                 # 脚底 + 水平中心对齐，避免切换时整个人跳一下
            dx = (b0[0] + b0[2]) // 2 - (b1[0] + b1[2]) // 2
            dy = b0[3] - b1[3]
            moved = Image.new("RGBA", base.size, (0, 0, 0, 0))
            moved.alpha_composite(sd, (dx, dy))
            sd = moved
        slp = sd
        slp.save(out / "frames" / "sleep_0.png")
        acts["sleep"] = {"frames": ["sleep_0.png"], "fps": 2, "loop": True, "fade": False,
                         "breath_period": 4.8, "breath_amp": 1.15}
        flat = None
    if a.sleep_png is None:
        flat = rgb0
        for cx, cy, rx, ry in eyes:                  # 二次曲面拟合：只从亮肤色环带取色
            flat = erase(flat, cx, cy + 8, int(rx * 1.05), int(ry * 0.95), ring_lo=1.32, ring_hi=2.5)
        flat = np.asarray(flat).astype(np.float32)
        lined = np.asarray(close_eyes(rgb0, eyes, feather=1)).astype(np.float32)
        keep_line = lined.mean(axis=2, keepdims=True) < flat.mean(axis=2, keepdims=True) - 22
        merged = np.where(keep_line, lined, flat)
        a0 = np.asarray(rgb0).astype(np.float32)
        hair = (a0[..., 0] > 165) & (a0[..., 0] - a0[..., 1] > 80)   # 刘海压到眼睛上，别被填掉
        merged[hair] = a0[hair]
        slp = Image.merge("RGBA", (Image.fromarray(merged.clip(0, 255).astype(np.uint8)).split()
                                   + (base.getchannel("A"),)))
        slp.save(out / "frames" / "sleep_0.png")
        acts["sleep"] = {"frames": ["sleep_0.png"], "fps": 2, "loop": True, "fade": False,
                         "breath_period": 4.8, "breath_amp": 1.15}

    # drag：悬空姿态（微旋转 + 上移）
    drg = base.rotate(-4, resample=Image.BICUBIC, center=(cw * 0.5, ch * 0.985), expand=False)
    lifted = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    lifted.alpha_composite(drg, (0, -8))
    lifted.save(out / "frames" / "drag_0.png")
    acts["drag"] = {"frames": ["drag_0.png"], "fps": 4, "loop": True, "grounded": False}

    meta = {
        "id": a.id,
        "canvas": [cw, ch],
        "actions": acts,
        "anchors": {"head": [0.5, 0.18], "body": [0.5, 0.42], "feet": [0.5, 0.95]},
        "default": "idle",
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→", out, "actions:", list(acts))


if __name__ == "__main__":
    main()

