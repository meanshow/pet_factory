"""输入校验 + 归一化画布。

产出：统一尺寸、脚底对齐、白底/透明两种形态，方便后续 SD 与对齐使用。
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from config import CANVAS
from pipeline.matting import extract_subject

MARGIN = 24
GROUND = 40  # 脚底距画布底部的留白


def validate(img: Image.Image) -> list[str]:
    """返回问题列表，空表示通过。"""
    issues: list[str] = []
    if min(img.size) < 512:
        issues.append(f"分辨率偏低（{img.width}x{img.height}），建议至少 512x768")
    if img.height < img.width * 0.9:
        issues.append("画幅偏横，桌宠通常是竖构图，可能不是全身立绘")

    # 底部很宽 → 多半是半身/被裁到裙摆，脚被切掉了
    arr = np.asarray(img.convert("RGB")).astype(np.int16)
    solid = ~((arr[..., 0] > 238) & (arr[..., 1] > 238) & (arr[..., 2] > 238))
    ys, xs = np.where(solid)
    if len(ys):
        bbox_h = ys.max() - ys.min() + 1
        max_w = solid.sum(1).max()
        bottom_w = solid[ys.max() - max(2, int(bbox_h * 0.02)):ys.max() + 1].sum(1).max()
        if bottom_w / max(max_w, 1) > 0.45:
            issues.append("画面底部很宽，疑似半身/脚被裁掉（桌宠会变成浮在地面上的半截人）")
    return issues


def normalize(img: Image.Image, canvas: tuple[int, int] = CANVAS) -> tuple[Image.Image, Image.Image]:
    """返回 (白底画布图, 透明画布图)。"""
    subj = extract_subject(img)
    cw, ch = canvas
    avail_h = ch - MARGIN * 2 - GROUND
    scale = avail_h / subj.height
    w = max(1, round(subj.width * scale))
    h = max(1, round(subj.height * scale))
    if w > cw - MARGIN * 2:  # 太宽（披风/翅膀），按宽度再压一次
        scale *= (cw - MARGIN * 2) / w
        w, h = max(1, round(subj.width * scale)), max(1, round(subj.height * scale))
    subj = subj.resize((w, h), Image.LANCZOS)

    x = (cw - w) // 2
    y = ch - GROUND - h
    rgba = Image.new("RGBA", canvas, (0, 0, 0, 0))
    rgba.alpha_composite(subj, (x, y))
    white = Image.new("RGBA", canvas, (255, 255, 255, 255))
    white.alpha_composite(rgba)
    return white.convert("RGB"), rgba


def silhouette(alpha_img: Image.Image) -> dict:
    """轮廓统计：包围盒、最大宽度所在高度、顶部 20% 宽度占比（用于判断 Q 版程度）。"""
    a = np.asarray(alpha_img.convert("RGBA"))[:, :, 3] / 255.0
    solid = a > 0.5
    ys, xs = np.where(solid)
    box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    widths = solid.sum(axis=1)
    h_idx = int(np.argmax(widths))
    total_h = box[3] - box[1] + 1
    top_band = solid[box[1]:box[1] + max(2, int(total_h * 0.2))]
    top_w = top_band.sum(axis=1).mean() if top_band.size else 0
    return {
        "box": box,
        "max_width_row": h_idx,
        "max_width_row_ratio": (h_idx - box[1]) / total_h,
        "top_width_ratio": float(top_w / max(widths.max(), 1)),
        "aspect": (box[2] - box[0] + 1) / total_h,
    }
