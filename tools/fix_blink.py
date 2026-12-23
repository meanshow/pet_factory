"""修复眨眼帧：把半闭眼改成真正闭眼，只重写 frames/blink_1.png，不重建整套资产。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from config import DATA
from pipeline.assets import BOTTOM, HEIGHT, PAD
from pipeline.generate import img2img
from pipeline.matting import extract_subject

PET = "exusiai2"
SRC = "exusiai"

cache = DATA / "_cache" / SRC
base = Image.open(cache / "best_chibi.png").convert("RGB")
w, h = base.size
head = base.crop((0, 0, w, int(h * 0.42)))
gh = int(round(576 * head.height / head.width / 8) * 8)

closed = img2img(head, extra="eyes completely closed, closed eyelids, calm sleeping face, "
                            "same face, same hair, closed eyes",
                 strength=0.62, steps=26, seed=777, size=(576, gh))
closed = closed.resize(head.size)
out = base.copy()
m = Image.new("L", head.size, 255)
d = np.asarray(m).copy()
d[-20:, :] = np.linspace(255, 0, 20)[:, None]
out.paste(closed, (0, 0), Image.fromarray(d))
out.save(cache / "v2_blink_full.png")

# 抠图 + 对齐到既有画布
rgba = extract_subject(out)
meta = json.loads((DATA / "pets" / PET / "meta.json").read_text(encoding="utf-8"))
cw, ch = meta["canvas"]
im = rgba.resize((max(1, round(rgba.width * HEIGHT / rgba.height)), HEIGHT), Image.LANCZOS)
canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
canvas.alpha_composite(im, ((cw - im.width) // 2, ch - BOTTOM - im.height))
canvas.save(DATA / "pets" / PET / "frames" / "blink_1.png")
print("blink_1 已更新", canvas.size)
