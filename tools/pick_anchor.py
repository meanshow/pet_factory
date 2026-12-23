"""半自动选定：先挑锚帧，再框两只眼睛，直接出"闭眼睡眠帧"。

为什么要有这一步：全自动在三个地方必然失手——Q 版候选里挑哪张（决定"是不是同一个角色"）、
眼睛在哪（绿发绿眼用颜色分不开）、嘴在哪（深色刘海会误命中）。这三件事人看一眼就知道，
所以把判断压缩成两次点击，其余全部保持自动。

用法（在项目根）：
    python tools/pick_anchor.py --cands data/_cache/green_pet/cand_*.png --out data/_cache/picked
    python tools/pick_anchor.py --cands data/_cache/green_pet/cand_*.png --out data/pets/green_pet

操作：
    1) 候选页：点卡片或按 1-4 选中，Enter 进入眼睛框选
    2) 眼睛页：在图上拖两个矩形框住左右眼（含眼白），右边实时给闭眼预览
       拖第三下会替换离鼠标最近的那个框；Backspace 清空
    3) Enter 保存（有 meta.json 就同时把 sleep 改成单帧 + 慢呼吸），Esc 退出
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from PIL import Image
from PyQt6.QtCore import QRect, Qt
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QApplication, QWidget

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.eyelid import close_eyes  # noqa: E402
from pipeline.sway import sway  # noqa: E402

SLEEP_SWAY = (-1.2, 4)   # 睡眠姿态：轻微左倾 + 下移 4px


def pil_to_pix(im: Image.Image) -> QPixmap:
    im = im.convert("RGBA")
    qim = QImage(im.tobytes("raw", "RGBA"), im.width, im.height,
                 QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(qim.copy())


class Picker(QWidget):
    def __init__(self, cands: list[Path], out_dir: Path):
        super().__init__()
        self.cands = cands
        self.out = out_dir
        self.stage = "pick"
        self.sel = 0
        self.hover = -1
        self.boxes: list[tuple[float, float, float, float]] = []
        self.drag_from = None
        self.drag_now = None
        self.anchor: Image.Image | None = None
        self.pix: QPixmap | None = None
        self.preview_pix: QPixmap | None = None
        self.preview, self.preview_face = None, None
        self.msg = ""
        self.setWindowTitle("选锚帧 → 框眼睛（Enter 确认 / Esc 退出）")
        self.resize(1280, 840)
        self.setMouseTracking(True)

    # ---------------- 候选页 ----------------
    def card_rects(self) -> list[QRect]:
        n = max(len(self.cands), 1)
        W, H = self.width(), self.height()
        pad, gap = 24, 16
        cols = min(n, 4)
        rows = (n + cols - 1) // cols
        cw = (W - pad * 2 - gap * (cols - 1)) // cols
        avail = (H - 100 - pad * 2 - gap * (rows - 1)) // max(rows, 1)
        ch = min(avail, int(cw * 1.42))
        total_h = rows * ch + (rows - 1) * gap
        y0 = 80 + max(((H - 100) - total_h) // 2, 0)
        out = []
        for i in range(n):
            r, c = divmod(i, cols)
            out.append(QRect(pad + c * (cw + gap), y0 + r * (ch + gap), cw, ch))
        return out

    def enter_eyes(self):
        if not self.cands:
            return
        self.anchor = Image.open(self.cands[self.sel]).convert("RGBA")
        self.pix = pil_to_pix(self.anchor)
        self.boxes.clear()
        self.preview = self.preview_pix = None
        self.stage = "eyes"
        self.update()

    # ---------------- 眼睛页 ----------------
    def img_view(self):
        W, H = self.width(), self.height()
        pw = int(W * 0.62)
        k = min((pw - 40) / self.anchor.width, (H - 120) / self.anchor.height)
        w, h = int(self.anchor.width * k), int(self.anchor.height * k)
        x = 20 + (pw - 40 - w) // 2
        y = 50 + (H - 120 - h) // 2
        return k, x, y, w, h

    def to_img(self, pos):
        k, x, y, w, h = self.img_view()
        return (pos.x() - x) / k, (pos.y() - y) / k

    def eyes(self):
        out = []
        for x0, y0, x1, y1 in self.boxes:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            # 框 → 参数的换算让实际覆盖比框大约 12%，吃掉眼缘那圈渲染色
            rx = max((x1 - x0) / 2 / 1.15, 3)
            ry = max((y1 - y0) / 2 / 1.05, 3)
            out.append((int(cx), int(cy + 1), int(rx), int(ry)))
        return out

    def refresh_preview(self):
        if len(self.boxes) < 2:
            self.preview = self.preview_pix = None
            return
        try:
            closed = close_eyes(self.anchor, self.eyes())
        except Exception as e:                    # 坐标异常时不要把窗口搞崩
            self.msg = f"预览失败：{e}"
            self.preview_pix = None
            return
        self.preview = closed
        xs = [b[0] for b in self.boxes] + [b[2] for b in self.boxes]
        ys = [b[1] for b in self.boxes] + [b[3] for b in self.boxes]
        span_x = max(xs) - min(xs)
        span_y = max(ys) - min(ys)
        x0, x1 = int(min(xs) - span_x * 0.25 - 12), int(max(xs) + span_x * 0.25 + 12)
        y0, y1 = int(min(ys) - span_y * 0.45 - 12), int(max(ys) + span_y * 0.55 + 12)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, closed.width), min(y1, closed.height)
        face = closed.crop((x0, y0, x1, y1))
        self.preview_face = face
        self.preview_pix = pil_to_pix(face)

    # ---------------- 保存 ----------------
    @staticmethod
    def fit_to_canvas(im: Image.Image, canvas) -> Image.Image:
        """把任意尺寸的立绘放进目标画布：等比缩放、水平居中、脚底对齐（顶 8 底 6）。"""
        cw, ch = int(canvas[0]), int(canvas[1])
        bb = im.getchannel("A").getbbox()
        body = im.crop(bb) if bb else im
        k = min((ch - 14) / body.height, (cw - 16) / body.width)
        body = body.resize((max(1, round(body.width * k)), max(1, round(body.height * k))),
                           Image.LANCZOS)
        can = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        can.paste(body, ((cw - body.width) // 2, ch - 6 - body.height), body)
        return can

    def apply(self) -> tuple[Path, Path]:
        if len(self.boxes) < 2:
            raise SystemExit("需要框住两只眼睛")
        frames = self.out / "frames"
        frames.mkdir(parents=True, exist_ok=True)

        closed = close_eyes(self.anchor, self.eyes())
        closed.putalpha(self.anchor.getchannel("A"))
        anchor = self.anchor

        meta_p = self.out / "meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else None
        if meta and meta.get("canvas"):
            closed = self.fit_to_canvas(closed, meta["canvas"])
            anchor = self.fit_to_canvas(anchor, meta["canvas"])

        W, H = anchor.size
        sleep = sway(closed, (0.5, (H - 6) / H),
                     angles=[SLEEP_SWAY[0]], bobs=[SLEEP_SWAY[1]])[0]

        idle_p, sleep_p = frames / "idle_0.png", frames / "sleep_0.png"
        if idle_p.exists() and meta_p.exists():
            shutil.copy2(idle_p, frames / "idle_0.prev.png")
        anchor.save(idle_p)
        sleep.save(sleep_p)

        if meta is not None:
            acts = meta.setdefault("actions", {})
            acts.setdefault("idle", {"frames": ["idle_0.png"], "fps": 3, "loop": True})
            acts["idle"]["frames"] = ["idle_0.png"]
            acts["sleep"] = {"frames": ["sleep_0.png"], "fps": 2, "loop": True,
                             "fade": False, "breath_period": 4.8, "breath_amp": 1.15}
            meta["canvas"] = [W, H]
            meta.setdefault("anchors", {})["feet"] = [0.5, round((H - 6) / H, 4)]
            meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return idle_p, sleep_p

    # ---------------- 事件 ----------------
    def mousePressEvent(self, e):
        if e.button() != Qt.MouseButton.LeftButton:
            return
        if self.stage == "pick":
            for i, r in enumerate(self.card_rects()):
                if r.contains(e.position().toPoint()):
                    self.sel = i
                    self.enter_eyes()
                    return
        else:
            x, y = self.to_img(e.position())
            if 0 <= x <= self.anchor.width and 0 <= y <= self.anchor.height:
                self.drag_from = (x, y)
                self.update()

    def mouseMoveEvent(self, e):
        if self.stage == "pick":
            h = -1
            for i, r in enumerate(self.card_rects()):
                if r.contains(e.position().toPoint()):
                    h = i
            if h != self.hover:
                self.hover = h
                self.update()
        elif self.drag_from:
            self.drag_now = self.to_img(e.position())
            self.update()

    def mouseReleaseEvent(self, e):
        if self.stage != "eyes" or not self.drag_from:
            return
        x1, y1 = self.to_img(e.position())
        x0, y0 = self.drag_from
        self.drag_from = self.drag_now = None
        box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        if box[2] - box[0] < 4 or box[3] - box[1] < 4:
            self.update()
            return
        if len(self.boxes) >= 2:                  # 第三个框替换离它最近的那个
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            d = [((b[0] + b[2]) / 2 - cx) ** 2 + ((b[1] + b[3]) / 2 - cy) ** 2
                 for b in self.boxes]
            self.boxes[d.index(min(d))] = box
        else:
            self.boxes.append(box)
        self.refresh_preview()
        self.update()

    def keyPressEvent(self, e):
        k = e.key()
        if k == Qt.Key.Key_Escape:
            if self.stage == "eyes":
                self.stage, self.boxes = "pick", []
                self.update()
            else:
                self.close()
        elif k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if self.stage == "pick":
                self.enter_eyes()
            else:
                try:
                    i, s = self.apply()
                    self.msg = f"已保存 {i.name} / {s.name} → {self.out}"
                except SystemExit as ex:
                    self.msg = str(ex)
                self.update()
        elif k == Qt.Key.Key_Backspace:
            self.boxes.clear()
            self.preview = self.preview_pix = None
            self.update()
        elif Qt.Key.Key_1 <= k <= Qt.Key.Key_4 and self.stage == "pick":
            i = k - Qt.Key.Key_1
            if i < len(self.cands):
                self.sel = i
                self.enter_eyes()

    # ---------------- 绘制 ----------------
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(30, 32, 36))
        p.setPen(QColor(235, 235, 235))
        p.setFont(QFont("Microsoft YaHei", 11))

        if self.stage == "pick":
            p.drawText(24, 42, "① 选锚帧：点击卡片或按 1-4，Enter 进入眼睛框选")
            p.setPen(QColor(150, 150, 155))
            p.setFont(QFont("Microsoft YaHei", 9))
            p.drawText(self.width() - 520, 42,
                       "候选来自 build_pet.py 的 Q 版化结果，挑设计最贴近原图的那张")
            for i, (r, path) in enumerate(zip(self.card_rects(), self.cands)):
                pm = QPixmap(str(path))
                box = r.adjusted(2, 2, -2, -2)
                p.fillRect(box, QColor(44, 47, 52))
                if not pm.isNull():
                    area = QRect(box.x() + 8, box.y() + 8, box.width() - 16, box.height() - 46)
                    sc = pm.scaled(area.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                   Qt.TransformationMode.SmoothTransformation)
                    p.drawPixmap(area.x() + (area.width() - sc.width()) // 2,
                                 area.y() + (area.height() - sc.height()) // 2, sc)
                p.setPen(QColor(240, 240, 240))
                p.setFont(QFont("Microsoft YaHei", 9))
                p.drawText(box.x() + 10, box.bottom() - 14,
                           f"{i + 1}. {path.name}  {pm.width()}×{pm.height()}")
                if i in (self.sel, self.hover):
                    p.setPen(QPen(QColor(90, 200, 140), 3))
                    p.drawRect(box)
            return

        # 眼睛页
        k, x, y, w, h = self.img_view()
        p.fillRect(QRect(x - 6, y - 6, w + 12, h + 12), QColor(44, 47, 52))
        if self.pix:
            p.drawPixmap(QRect(x, y, w, h), self.pix)

        p.setPen(QColor(235, 235, 235))
        p.drawText(24, 32, "② 拖两个框住左右眼（含眼白）；拖第三下替换最近的框；"
                            "Backspace 清空；Enter 保存")

        for b in self.boxes:
            r = QRect(int(x + b[0] * k), int(y + b[1] * k),
                      int((b[2] - b[0]) * k), int((b[3] - b[1]) * k))
            p.setPen(QPen(QColor(90, 200, 140), 2))
            p.drawRect(r)
        if self.drag_from and self.drag_now:
            (a1, b1), (a2, b2) = self.drag_from, self.drag_now
            p.setPen(QPen(QColor(250, 200, 90), 2, Qt.PenStyle.DashLine))
            p.drawRect(QRect(int(x + min(a1, a2) * k), int(y + min(b1, b2) * k),
                             int(abs(a2 - a1) * k), int(abs(b2 - b1) * k)))

        # 右侧预览
        px = int(self.width() * 0.62) + 10
        p.setPen(QColor(200, 200, 200))
        p.drawText(px, 50, "闭眼预览（局部放大）")
        if self.preview_pix:
            area = QRect(px, 64, self.width() - px - 20, self.height() - 140)
            sc = self.preview_pix.scaled(area.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                         Qt.TransformationMode.SmoothTransformation)
            p.drawPixmap(area.x() + (area.width() - sc.width()) // 2, area.y(), sc)
        else:
            p.setPen(QColor(140, 140, 145))
            p.drawText(px, 96, "框好两只眼睛后这里出闭眼预览")

        p.setPen(QColor(120, 220, 160) if self.msg else QColor(140, 140, 145))
        p.setFont(QFont("Microsoft YaHei", 10))
        p.drawText(24, self.height() - 18,
                   self.msg or "提示：框住整只眼（含眼白）即可，程序会自动外扩约 12%；太大容易抹到眉毛/刘海")


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", nargs="+", required=True, help="候选图片路径/通配符")
    ap.add_argument("--out", required=True, help="输出目录（有 meta.json 就一并更新）")
    a = ap.parse_args()

    cands: list[Path] = []
    for pat in a.cands:
        cands.extend(sorted(Path().glob(pat)) if any(c in pat for c in "*?[") else [Path(pat)])
    cands = [c for c in cands if c.exists()]
    if not cands:
        raise SystemExit("没有找到候选图")

    app = QApplication(sys.argv)
    from PyQt6.QtGui import QFontDatabase
    for f in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc",
              "C:/Windows/Fonts/simhei.ttf"):
        if Path(f).exists():
            QFontDatabase.addApplicationFont(f)
    w = Picker(cands, Path(a.out))
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
