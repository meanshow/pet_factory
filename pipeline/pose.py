"""OpenPose 骨架模板：手写 18 关键点，精确控制 Q 版角色的姿态。

坐标归一化到 (0,1)，按 512x768 画布定义；chibi 比例 = 头占约 40% 身高。
姿态由骨架决定 → 左右手、蹲、腾空不再靠提示词碰运气。
"""
from __future__ import annotations

from PIL import Image, ImageDraw

# COCO-18: 0鼻 1颈 2右肩 3右肘 4右腕 5左肩 6左肘 7左腕
#          8右胯 9右膝 10右踝 11左胯 12左膝 13左踝 14右眼 15左眼 16右耳 17左耳
LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10),
         (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]

# OpenPose 官方配色，ControlNet 对颜色敏感，不要改
COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0),
          (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255),
          (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255),
          (255, 0, 255), (255, 0, 170), (255, 0, 85)]


def _k(p: dict) -> dict:
    """便捷构造：以 (x, y) 对给关键点，缺省用镜像补齐。"""
    return p


def _mirror(x: float) -> float:
    return 1.0 - x


def skeleton(pose: dict) -> list[tuple[float, float]]:
    """把姿态字典展开成 18 点列表，左右对称项自动镜像。"""
    pts = [(0.5, 0.5)] * 18
    for idx, xy in pose.items():
        pts[int(idx)] = xy
    # 未给的点用镜像/就近补齐，避免骨架缺肢
    pairs = [(2, 5), (3, 6), (4, 7), (8, 11), (9, 12), (10, 13), (14, 15), (16, 17)]
    for a, b in pairs:
        if pose.get(a) and not pose.get(b):
            pts[b] = (_mirror(pts[a][0]), pts[a][1])
        elif pose.get(b) and not pose.get(a):
            pts[a] = (_mirror(pts[b][0]), pts[b][1])
    return pts


# ---------------- 姿态模板 ----------------
# 站姿基线：头中心 y≈0.22，颈 0.31，肩 0.33，胯 0.55，膝 0.70，踝 0.86
BASE = {
    0: (0.50, 0.27),   # 鼻
    1: (0.50, 0.33),   # 颈
    2: (0.38, 0.36),   # 右肩
    5: (0.62, 0.36),   # 左肩
    3: (0.33, 0.50),   # 右肘
    6: (0.67, 0.50),   # 左肘
    4: (0.30, 0.64),   # 右腕（压到胯下，避免模型把手画到脸/胸口）
    7: (0.70, 0.64),   # 左腕
    8: (0.44, 0.56),   # 右胯
    11: (0.56, 0.56),  # 左胯
    9: (0.44, 0.71),   # 右膝
    12: (0.56, 0.71),  # 左膝
    10: (0.44, 0.87),  # 右踝
    13: (0.56, 0.87),  # 左踝
    14: (0.465, 0.245),  # 右眼
    15: (0.535, 0.245),  # 左眼
    16: (0.425, 0.255),  # 右耳
    17: (0.575, 0.255),  # 左耳
}


def _merge(**kw) -> list[tuple[float, float]]:
    p = dict(BASE)
    p.update({int(k[1:]): v for k, v in kw.items()})
    return skeleton(p)


POSES = {
    # 常态站立
    "stand": _merge(),
    # 单手挥手（画面左侧的手 = 角色右手抬起，另一只手必须显式按在身侧，否则模型会画成双手举）
    "wave_up": _merge(k3=(0.28, 0.34), k4=(0.22, 0.19),
                      k6=(0.68, 0.50), k7=(0.71, 0.65)),
    "wave_mid": _merge(k3=(0.27, 0.37), k4=(0.21, 0.25),
                       k6=(0.68, 0.50), k7=(0.71, 0.65)),
    "wave_low": _merge(k3=(0.29, 0.41), k4=(0.25, 0.33),
                       k6=(0.68, 0.50), k7=(0.71, 0.65)),
    # 跳跃：蹲（压腿）、腾空（收腿 + 举手）、落地（微屈）
    "hop_crouch": _merge(k8=(0.44, 0.60), k11=(0.56, 0.60), k9=(0.38, 0.72),
                         k12=(0.62, 0.72), k10=(0.40, 0.85), k13=(0.60, 0.85),
                         k3=(0.32, 0.50), k6=(0.68, 0.50), k4=(0.28, 0.62), k7=(0.72, 0.62)),
    "hop_air": _merge(k0=(0.50, 0.22), k1=(0.50, 0.28), k2=(0.40, 0.29), k5=(0.60, 0.29),
                      k3=(0.33, 0.20), k6=(0.67, 0.20), k4=(0.27, 0.10), k7=(0.73, 0.10),
                      k8=(0.44, 0.50), k11=(0.56, 0.50), k9=(0.34, 0.62), k12=(0.66, 0.62),
                      k10=(0.26, 0.58), k13=(0.74, 0.58)),
    "hop_land": _merge(k8=(0.44, 0.58), k11=(0.56, 0.58), k9=(0.40, 0.72),
                       k12=(0.60, 0.72), k10=(0.41, 0.86), k13=(0.59, 0.86),
                       k3=(0.32, 0.50), k6=(0.68, 0.50), k4=(0.27, 0.64), k7=(0.73, 0.64)),
    # 睡觉：头低垂、双手自然垂在身侧
    "sleep": _merge(k0=(0.50, 0.30), k1=(0.50, 0.35), k3=(0.33, 0.51), k6=(0.67, 0.51),
                    k4=(0.30, 0.66), k7=(0.70, 0.66)),
    # 被拖动：身体被提起、手臂半张、脚尖下垂（不做"双手举过头"，那会让模型画出戏剧化背光/阴影）
    "drag": _merge(k1=(0.50, 0.34), k2=(0.39, 0.37), k5=(0.61, 0.37),
                   k3=(0.31, 0.50), k6=(0.69, 0.50), k4=(0.25, 0.60), k7=(0.75, 0.60),
                   k8=(0.44, 0.57), k11=(0.56, 0.57), k9=(0.42, 0.73), k12=(0.58, 0.73),
                   k10=(0.41, 0.88), k13=(0.59, 0.88)),
}


def shift(name: str, dx: float = 0.0, dy: float = 0.0) -> list[tuple[float, float]]:
    """整体平移一个模板（做呼吸/重心微动，幅度 0.5%~1% 就够）。"""
    return [(x + dx, y + dy) for x, y in POSES[name]]


POSES.update({
    "idle_a": POSES["stand"],
    "idle_b": shift("stand", 0.004, 0.010),
    "idle_c": shift("stand", -0.002, 0.004),
    "idle_d": shift("stand", -0.008, 0.008),
    "sleep_b": shift("sleep", 0.0, 0.012),
})


def _rot_pose(pts, deg: float, cx: float = 0.5, cy: float = 0.42):
    """把整副骨架绕 (cx,cy) 旋转 deg 度（用于「被拎起」的倾斜姿态）。"""
    import math

    a = math.radians(deg)
    ca, sa = math.cos(a), math.sin(a)
    out = []
    for x, y in pts:
        dx, dy = x - cx, y - cy
        out.append((cx + dx * ca - dy * sa, cy + dx * sa + dy * ca))
    return out


# 拖拽/被拎起：双臂下垂略张开、双腿一前一后悬空，整体倾斜 15°（比原来的 drag 姿态更明显）
_drag_lift = list(POSES["drag"])
_drag_lift[4] = (0.23, 0.64)
_drag_lift[7] = (0.77, 0.62)
_drag_lift[10] = (0.34, 0.90)
_drag_lift[13] = (0.62, 0.86)
_drag_lift[9] = (0.36, 0.74)
_drag_lift[12] = (0.58, 0.72)
POSES["drag_lift"] = _rot_pose(_drag_lift, -15, 0.5, 0.42)


def draw(name: str, size: tuple[int, int] = (512, 768), width: int | None = None) -> Image.Image:
    """画成 ControlNet 能吃的黑底骨架图。"""
    pts = POSES[name]
    w, h = size
    lw = width or max(3, round(w / 90))
    r = max(3, round(w / 110))
    im = Image.new("RGB", size, (0, 0, 0))
    d = ImageDraw.Draw(im)
    xy = [(int(x * w), int(y * h)) for x, y in pts]
    for i, (a, b) in enumerate(LIMBS):
        d.line([xy[a], xy[b]], fill=COLORS[i % len(COLORS)], width=lw)
    for i, (x, y) in enumerate(xy):
        col = COLORS[i % len(COLORS)]
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
    return im


if __name__ == "__main__":
    from pathlib import Path

    out = Path("data/_cache/poses")
    out.mkdir(parents=True, exist_ok=True)
    for n in POSES:
        draw(n).save(out / f"{n}.png")
    print("saved", len(POSES), "pose skeletons ->", out)
