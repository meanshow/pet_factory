"""锚帧 → 桌宠五动作资产（idle / wave / hop / sleep / drag）。

与 tools/make_stand_pet.py 同源：一张锚帧 + 程序化形变，一致性 100%，不依赖再出图。
供工作台（app.py）与命令行复用。

    from pipeline.petbuild import build_from_anchor
    out = build_from_anchor(anchor_rgba, "mypet", data_dir, eyes=[(cx, cy, rx, ry), ...])
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

import pipeline.eyelid as EL
from pipeline.eyelid import close_eyes
from pipeline.hop import hop
from pipeline.matting import extract_subject
from pipeline.sway import sway

HEIGHT = 640   # 贴图角色高度
PAD = 8        # 上下留白
PAD_X = 64     # 左右留白：给挥手 ±10° 摆动留出空间，避免宽发/双马尾被画布裁边
BOTTOM = 6     # 脚底留白

# 挥手：单帧绕脚底左右摆 16 帧（±10°，顶点伴 3px 上浮）——幅度太小在 200px 下看不出来
WAVE_ANGLES = (0, -3, -6, -9, -10, -9, -6, -3, 0, 3, 6, 9, 10, 9, 6, 3)
WAVE_BOBS = tuple(-round(abs(a) / 10 * 3) for a in WAVE_ANGLES)

# 拖拽：像被拎起来一样——绕上身旋转、略微缩小、整体悬空，4 帧轻晃（而不是几乎看不出的 -4°）
DRAG_POSES = ((-8, -4), (-11, -6), (-12, -6), (-9, -4))   # (角度, 纵向偏移px)

# 用模型重画了挥手姿势图之后的动画：小幅摆动让抬起的手左右晃（同一张图，不会换手）
WAVE_POSE_ANGLES = (0, -2, -3, -4, -3, -2, 0, 2, 3, 4, 3, 2)
WAVE_POSE_BOBS = tuple(-1 if abs(a) >= 3 else 0 for a in WAVE_POSE_ANGLES)


def _torso_x(img: Image.Image) -> float:
    """躯干重心（0.30~0.55 高度带 alpha 重心），用于不同姿势间水平对齐。"""
    a = np.asarray(img.convert("RGBA"))[:, :, 3].astype(np.float32) / 255.0
    h, w = a.shape
    band = a[int(h * 0.30):int(h * 0.55)]
    weights = band.sum(0)
    if weights.sum() <= 0:
        return w / 2
    return float((weights * np.arange(w)).sum() / weights.sum())


def pose_to_canvas(pose_img: Image.Image, ref_canvas: Image.Image) -> Image.Image:
    """模型生成的姿势图（白底 RGB）→ 抠图、缩到同身高、按躯干重心对齐到参考画布。"""
    subj = extract_subject(pose_img.convert("RGB"))
    cw, ch = ref_canvas.size
    scale = HEIGHT / max(subj.height, 1)
    if subj.width * scale > cw - 16:
        scale = (cw - 16) / subj.width
    w, h = max(1, round(subj.width * scale)), max(1, round(subj.height * scale))
    subj = subj.resize((w, h), Image.LANCZOS)
    tx, px = _torso_x(ref_canvas), _torso_x(subj)
    x = round(tx - px)
    x = min(max(x, 4), max(0, cw - w - 4))
    y = ch - BOTTOM - h
    can = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    can.alpha_composite(subj, (x, y))
    return can


def _local_skin(a, cx, cy, rx, ry, alpha_ch):
    """眼周环带中值色：在纯白脸上，全局"亮且不饱和"会偏亮，留出可见椭圆印。"""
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


def trim_rgba(im: Image.Image) -> Image.Image:
    """裁到 alpha 包围盒。"""
    im = im.convert("RGBA")
    bb = im.getchannel("A").getbbox()
    return im.crop(bb) if bb else im


def to_canvas(body: Image.Image) -> tuple[Image.Image, float, int, int]:
    """把角色放进统一画布：高 640、水平居中、脚底留 6px。返回 (画布, 缩放比, x, y)。"""
    body = body.convert("RGBA")
    h = HEIGHT
    w = max(1, round(body.width * h / body.height))
    if w > round(HEIGHT * 1.6):                       # 极宽图（披风/翅膀）按宽度收一下
        w = round(HEIGHT * 1.6)
        h = max(1, round(body.height * w / body.width))
    im = body.resize((w, h), Image.LANCZOS)
    cw, ch = w + PAD_X * 2, h + BOTTOM + PAD
    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    x, y = (cw - w) // 2, ch - BOTTOM - h
    canvas.alpha_composite(im, (x, y))
    return canvas, w / body.width, x, y


def drag_frames(base: Image.Image) -> list[Image.Image]:
    """悬空拖拽帧：绕上身(0.30h)倾斜 ±8~12°、缩到 94%、略上移，4 帧轻晃。"""
    w, h = base.size
    out = []
    for ang, dy in DRAG_POSES:
        r = base.rotate(ang, resample=Image.BICUBIC, center=(w * 0.5, h * 0.30), expand=False)
        r = r.resize((round(w * 0.94), round(h * 0.94)), Image.LANCZOS)
        can = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        can.alpha_composite(r, ((w - r.width) // 2, (h - r.height) // 2 + dy))
        out.append(can)
    return out


def _eyes_to_canvas(eyes, bb, sc, ox, oy):
    """eyes 是锚帧原始坐标（未裁剪）；换算到画布坐标。"""
    out = []
    for cx, cy, rx, ry in eyes or []:
        bx, by = cx - bb[0], cy - bb[1]
        out.append((round(ox + bx * sc), round(oy + by * sc),
                    max(4, round(rx * sc)), max(4, round(ry * sc))))
    return out


def _closed_sleep(base: Image.Image, eyes_canvas) -> Image.Image:
    rgb0 = base.convert("RGB")
    closed = close_eyes(rgb0, eyes_canvas, feather=1).convert("RGBA")
    closed.putalpha(base.getchannel("A"))
    return closed




def build_from_anchor(anchor: Image.Image, pet_id: str, out_root: Path | str,
                      eyes: list[tuple[int, int, int, int]] | None = None,
                      display_name: str | None = None,
                      source: str | None = None,
                      pose_src: dict | None = None,
                      wave_frames: list | None = None,
                      sleep_src=None,
                      drag_src=None) -> Path:
    """锚帧（任意尺寸 RGBA，透明底）→ data/pets/<pet_id>/。

    eyes: 源图坐标系下的 (cx, cy, rx, ry)，两眼若干；缺省则 sleep 只做慢呼吸（不闭眼）。
    pose_src: 可选 {"wave": png, "drag": png}——模型以 Q 版锚帧为参考重画的姿势图；
              缺省或某项为空则退回单锚帧程序化形变。
    wave_frames: 可选，图像大模型 API 生成的挥手连续帧（白底 RGB 路径或 PIL 图），
                 逐帧抠图并对齐到与锚帧相同的画布；优先于 pose_src["wave"]；
                 单向后自动正放+倒放拼成来回（10 → 20 帧）。
    sleep_src: 可选，图像大模型 API 生成的闭眼睡眠图（白底 RGB 路径或 PIL 图）；
               提供时直接抠图对齐作为 sleep_0，不再用 eyes 几何闭眼。
    drag_src: 可选，图像大模型 API 生成的拖拽姿势单图（被从后拎起、四肢下垂）；
              抠图对齐后作为 drag_0，优先于 pose_src["drag"] 与程序化倾斜。
    """
    out_root = Path(out_root)
    anchor = anchor.convert("RGBA")
    bb = anchor.getchannel("A").getbbox()
    if bb is None:
        raise ValueError("锚帧是全透明的，无法生成桌宠")
    body = anchor.crop(bb)
    base, sc, ox, oy = to_canvas(body)
    cw, ch = base.size

    out = out_root / pet_id
    (out / "frames").mkdir(parents=True, exist_ok=True)

    acts: dict[str, dict] = {}

    # idle：单帧 + 程序呼吸
    base.save(out / "frames" / "idle_0.png")
    acts["idle"] = {"frames": ["idle_0.png"], "fps": 3, "loop": True,
                    "breath_period": 3.4, "breath_amp": 1.0}

    # wave：单帧绕脚底左右摆 16 帧（±10° + 3px 上浮）——幅度太小在 200px 下看不出来
    # 若提供了模型重画的挥手姿势图，就用该姿势 ±4° 晃 12 帧（真抬起手，同一张图不换手）
    # 若提供了图像大模型 API 生成的连续帧，则逐帧抠图对齐后直接用（真·连续挥手）
    feet = (0.5, (ch - BOTTOM) / ch)
    pose_src = pose_src or {}

    def _as_img(x):
        return x.convert("RGB") if isinstance(x, Image.Image) else Image.open(x).convert("RGB")

    api_waves = [pose_to_canvas(_as_img(x), base) for x in (wave_frames or [])]
    wave_base = pose_to_canvas(Image.open(pose_src["wave"]), base) if pose_src.get("wave") else None
    if api_waves:
        # API 连续帧是单向素材（如 10 帧从左到右）：正放 + 倒放拼成一次完整来回（10 → 20 帧）
        waves = api_waves + api_waves[::-1] if len(api_waves) > 1 else api_waves
        wave_fps = 12
    elif wave_base is not None:
        waves = sway(wave_base, anchor=feet, angles=WAVE_POSE_ANGLES, bobs=WAVE_POSE_BOBS)
        wave_fps = 12
    else:
        waves = sway(base, anchor=feet, angles=WAVE_ANGLES, bobs=WAVE_BOBS)
        wave_fps = 12
    for p in (out / "frames").glob("wave_*.png"):
        p.unlink()
    for i, im in enumerate(waves):
        im.save(out / "frames" / f"wave_{i}.png")
    acts["wave"] = {"frames": [f"wave_{i}.png" for i in range(len(waves))],
                    "fps": wave_fps, "loop": True, "fade": False,
                    **({"ai_pose": True} if (api_waves or wave_base is not None) else {}),
                    **({"api_wave": True} if api_waves else {}),
                    **({"pingpong": True} if len(api_waves) > 1 else {})}

    # hop：单帧 6 阶段纵向形变
    hops = hop(base)
    for i, im in enumerate(hops):
        im.save(out / "frames" / f"hop_{i}.png")
    acts["hop"] = {"frames": [f"hop_{i}.png" for i in range(len(hops))],
                   "fps": 10, "loop": False, "fade": False, "grounded": False}

    # sleep：闭眼单帧（轻倾 + 慢呼吸）；没有眼睛坐标就保持睁眼慢呼吸
    # 若提供了图像大模型 API 生成的闭眼图，则直接抠图对齐后作为 sleep_0
    api_sleep = pose_to_canvas(_as_img(sleep_src), base) if sleep_src is not None else None
    eyes_canvas = _eyes_to_canvas(eyes, bb, sc, ox, oy)
    if api_sleep is not None:
        slp = sway(api_sleep, anchor=feet, angles=[-1.5], bobs=[4])[0]
    elif eyes_canvas:
        closed = _closed_sleep(base, eyes_canvas)
        slp = sway(closed, anchor=feet, angles=[-1.5], bobs=[4])[0]
    else:
        slp = base.copy()
    slp.save(out / "frames" / "sleep_0.png")
    acts["sleep"] = {"frames": ["sleep_0.png"], "fps": 2, "loop": True, "fade": False,
                     "breath_period": 4.8, "breath_amp": 1.15,
                     **({"api_sleep": True} if api_sleep is not None else {})}

    # drag：悬空拖拽（API 拖拽单图 > 模型重画姿势图 > 程序化倾斜 4 帧轻晃）
    api_drag = pose_to_canvas(_as_img(drag_src), base) if drag_src is not None else None
    drag_base = pose_to_canvas(Image.open(pose_src["drag"]), base) if pose_src.get("drag") else None
    if api_drag is not None:
        drgs = [api_drag]
    elif drag_base is not None:
        drgs = [drag_base]
    else:
        drgs = drag_frames(base)
    for p in (out / "frames").glob("drag_*.png"):
        p.unlink()
    for i, im in enumerate(drgs):
        im.save(out / "frames" / f"drag_{i}.png")
    acts["drag"] = {"frames": [f"drag_{i}.png" for i in range(len(drgs))],
                    "fps": 4, "loop": True, "fade": False, "grounded": False,
                    **({"ai_pose": True} if (api_drag is not None or drag_base is not None) else {}),
                    **({"api_drag": True} if api_drag is not None else {})}

    meta = {
        "id": pet_id,
        "name": display_name or pet_id,
        "canvas": [cw, ch],
        "actions": acts,
        "anchors": {"head": [0.5, 0.18], "body": [0.5, 0.42], "feet": list(feet)},
        "default": "idle",
        "source": source or "",
        "closed_eyes": bool(eyes_canvas or api_sleep is not None),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
    return out


def refresh_motion(pet_dir: Path | str, wave: bool = True, drag: bool = True,
                   repad: bool = True) -> dict:
    """给已生成的桌宠重做 wave / drag 动作帧（不碰 idle/sleep/hop，不动已选的闭眼）。

    旧版 wave（±6°）和 drag（-4°+8px）在 200px 下几乎看不出变化；这里换成
    ±10° 16 帧挥手 + 悬空倾斜 4 帧拖拽，并把画布左右加宽以免摆动被裁边。
    """
    pet_dir = Path(pet_dir)
    meta_p = pet_dir / "meta.json"
    frames_dir = pet_dir / "frames"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    cw, ch = meta["canvas"]
    info = {"repadded": False, "wave": 0, "drag": 0}
    idle_p = frames_dir / "idle_0.png"
    idle = Image.open(idle_p).convert("RGBA")

    if repad:
        bb = idle.getchannel("A").getbbox()
        body_w = (bb[2] - bb[0]) if bb else cw
        target = max(cw, body_w + PAD_X * 2)
        if (target - cw) % 2:
            target += 1
        if target > cw:
            dx = (target - cw) // 2
            for p in sorted(frames_dir.glob("*.png")):
                try:
                    im = Image.open(p).convert("RGBA")
                except Exception:
                    continue
                if im.size != (cw, ch):
                    continue
                can = Image.new("RGBA", (target, ch), (0, 0, 0, 0))
                can.alpha_composite(im, (dx, 0))
                can.save(p)
            cw = target
            meta["canvas"] = [cw, ch]
            info["repadded"] = True

    base = Image.open(idle_p).convert("RGBA")
    feet = (0.5, (ch - BOTTOM) / ch)

    if wave:
        for p in frames_dir.glob("wave_*.png"):
            p.unlink()
        waves = sway(base, anchor=feet, angles=WAVE_ANGLES, bobs=WAVE_BOBS)
        for i, im in enumerate(waves):
            im.save(frames_dir / f"wave_{i}.png")
        meta["actions"]["wave"] = {"frames": [f"wave_{i}.png" for i in range(len(waves))],
                                   "fps": 12, "loop": True, "fade": False}
        info["wave"] = len(waves)

    if drag:
        for p in frames_dir.glob("drag_*.png"):
            p.unlink()
        drgs = drag_frames(base)
        for i, im in enumerate(drgs):
            im.save(frames_dir / f"drag_{i}.png")
        meta["actions"]["drag"] = {"frames": [f"drag_{i}.png" for i in range(len(drgs))],
                                   "fps": 4, "loop": True, "fade": False, "grounded": False}
        info["drag"] = len(drgs)

    meta.setdefault("anchors", {})["feet"] = [0.5, round(feet[1], 4)]
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def apply_pose_frames(pet_dir: Path | str, wave_path: str | None = None,
                      drag_path: str | None = None) -> dict:
    """给已有桌宠换上模型重画的挥手/拖拽姿势（以现有 idle_0 为基准对齐躯干重心与脚底）。"""
    pet_dir = Path(pet_dir)
    frames_dir = pet_dir / "frames"
    meta_p = pet_dir / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    cw, ch = meta["canvas"]
    idle = Image.open(frames_dir / "idle_0.png").convert("RGBA")
    info = {}
    if wave_path:
        wb = pose_to_canvas(Image.open(wave_path), idle)
        feet = (0.5, (ch - BOTTOM) / ch)
        waves = sway(wb, anchor=feet, angles=WAVE_POSE_ANGLES, bobs=WAVE_POSE_BOBS)
        for p in frames_dir.glob("wave_*.png"):
            p.unlink()
        for i, im in enumerate(waves):
            im.save(frames_dir / f"wave_{i}.png")
        meta["actions"]["wave"] = {"frames": [f"wave_{i}.png" for i in range(len(waves))],
                                   "fps": 12, "loop": True, "fade": False, "ai_pose": True}
        info["wave"] = len(waves)
    if drag_path:
        db = pose_to_canvas(Image.open(drag_path), idle)
        for p in frames_dir.glob("drag_*.png"):
            p.unlink()
        db.save(frames_dir / "drag_0.png")
        meta["actions"]["drag"] = {"frames": ["drag_0.png"], "fps": 4, "loop": True,
                                   "fade": False, "grounded": False, "ai_pose": True}
        info["drag"] = 1
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return info