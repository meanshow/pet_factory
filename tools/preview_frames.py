"""把某只宠物的全部动作帧拼成一张总览图。

    python tools/preview_frames.py --pet data/pets/mypet --out data/_cache/frames_sheet.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = r"C:\Windows\Fonts\msyh.ttc"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pet", default="data/pets/mypet")
    ap.add_argument("--out", default="data/_cache/frames_sheet.png")
    ap.add_argument("--cell", type=int, default=300)
    a = ap.parse_args()

    frames = sorted(Path(a.pet, "frames").glob("*.png"))
    cols, W, H = 4, a.cell, a.cell
    rows = (len(frames) + cols - 1) // cols
    sheet = Image.new("RGB", (W * cols, H * rows), (238, 240, 246))
    d = ImageDraw.Draw(sheet)
    f = ImageFont.truetype(FONT, 18)
    for i, p in enumerate(frames):
        im = Image.open(p)
        im.thumbnail((W - 16, H - 40))
        x, y = (i % cols) * W, (i // cols) * H
        chk = Image.new("RGB", (W - 16, H - 40), (255, 255, 255))
        for yy in range(0, H - 40, 14):
            for xx in range(0, W - 16, 14):
                if (xx // 14 + yy // 14) % 2:
                    chk.paste((214, 221, 232), (xx, yy, xx + 13, yy + 13))
        chk.paste(im, ((W - 16 - im.width) // 2, (H - 40 - im.height)))
        sheet.paste(chk, (x + 8, y + 32))
        d.text((x + 10, y + 6), p.stem, fill=(30, 34, 42), font=f)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out)
    print("saved", a.out, sheet.size, len(frames))


if __name__ == "__main__":
    main()
