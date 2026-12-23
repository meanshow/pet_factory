"""Q 版桌宠工坊：一张图 → Q 版候选 → 选锚帧 → 框眼睛 → 生成桌宠并显示 → 大模型对话。

三页向导 + 完成页；后台线程跑 SD 出图 / 抠图 / 建资产 / 视觉模型，界面不卡。
"""
from __future__ import annotations

import json
import re
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image
from PyQt6.QtCore import QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QFrame,
                             QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
                             QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy,
                             QSpinBox, QStackedWidget, QVBoxLayout, QWidget)

from config import DATA
from pipeline import imageapi, llm
from pipeline.eyelid import close_eyes
from pipeline.petbuild import build_from_anchor
from pipeline.petgen import generate_candidates, matte_full
from pipeline.preprocess import validate
from player.chat_window import ChatWindow
from player.dialogs import ProfileDialog, SettingsDialog
from player.pet_window import PetWindow
from player.ui_common import ACCENT, QSS, FnWorker, load_fonts, pil_to_pix, rounded_pix

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
PETS = DATA / "pets"
WORKSHOP_CACHE = DATA / "_cache" / "workshop"


def sanitize_id(name: str) -> str:
    s = re.sub(r'[\\/:*?"<>|\s]+', "_", (name or "").strip()).strip("._")
    s = re.sub(r"[^\w\u4e00-\u9fff-]", "", s)
    return (s or "pet")[:32]


def unique_pet_id(base: str) -> str:
    cand, i = base, 2
    while (PETS / cand).exists():
        cand = f"{base}_{i}"
        i += 1
    return cand


# ============================ 控件 ============================
class ImageDrop(QLabel):
    clicked = pyqtSignal()
    dropped = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(230)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._empty_text()
        self.setStyleSheet(
            "QLabel { background:#1b1c24; border:2px dashed #444a66; border-radius:12px;"
            " color:#8f92a8; font-size:13px; }"
            "QLabel:hover { border-color:#7c6cf5; color:#c9cbe0; }")

    def _empty_text(self):
        self.setPixmap(QPixmap())
        self.setText("点击选择角色图片，或把立绘拖到这里\n支持 PNG / JPG / WEBP / BMP")

    def set_image(self, path: str | Path):
        im = Image.open(path).convert("RGBA")
        self.setPixmap(rounded_pix(pil_to_pix(im), QSize(190, 210), radius=10, bg="#2a2d3d"))

    def clear_image(self):
        self._empty_text()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if p.lower().endswith(IMG_EXT) and Path(p).exists():
                self.dropped.emit(p)
                break


class CandCard(QFrame):
    clicked = pyqtSignal(int)
    activated = pyqtSignal(int)

    def __init__(self, idx: int, path: Path, score: dict | None, parent=None):
        super().__init__(parent)
        self.idx = idx
        self.setObjectName("card")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)
        pic = QLabel()
        pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pic.setFixedSize(216, 296)
        im = Image.open(path)
        pic.setPixmap(rounded_pix(pil_to_pix(im), QSize(216, 296), radius=10, bg="#2a2d3d"))
        lay.addWidget(pic, 0, Qt.AlignmentFlag.AlignCenter)
        cap = f"候选 {idx + 1}"
        if score and "total" in score:
            cap += f"　综合分 {score['total']:.3f}"
            cap += f"　CLIP {score.get('clip', 0):.2f}"
        lab = QLabel(cap)
        lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lab.setObjectName("muted")
        lay.addWidget(lab)
        self.set_selected(False)

    def set_selected(self, on: bool):
        self.setStyleSheet(
            "QFrame#card { background:#2b2d40; border:2px solid #7c6cf5; border-radius:14px; }"
            if on else
            "QFrame#card { background:#242633; border:2px solid #323548; border-radius:14px; }"
            "QFrame#card:hover { border-color:#545a80; }")

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.idx)

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.activated.emit(self.idx)


class PoseCard(QFrame):
    """姿势候选卡：idx=-1 表示「程序化形变（同一张图）」。"""
    clicked = pyqtSignal(str, object)

    def __init__(self, pose: str, idx: int, img: Image.Image, caption: str, parent=None):
        super().__init__(parent)
        self.setObjectName("poseCard")
        self.pose_key = pose
        self.idx = idx
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(5)
        pic = QLabel()
        pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pic.setFixedSize(178, 248)
        pic.setStyleSheet("background:transparent; border:none;")
        im = img.convert("RGBA")
        white = Image.new("RGBA", im.size, (245, 245, 248, 255))
        white.alpha_composite(im)
        pic.setPixmap(rounded_pix(pil_to_pix(white.convert("RGB")), QSize(178, 248),
                                  radius=10, bg="#f5f5f8"))
        lay.addWidget(pic, 0, Qt.AlignmentFlag.AlignCenter)
        lab = QLabel(caption)
        lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lab.setObjectName("muted")
        lab.setStyleSheet("background:transparent; border:none; color:#9a9db8; font-size:12px;")
        lay.addWidget(lab)
        self.set_selected(False)

    def set_selected(self, on: bool):
        self.setStyleSheet(
            "QFrame#poseCard { background:#2b2d40; border:2px solid #7c6cf5; border-radius:14px; }"
            if on else
            "QFrame#poseCard { background:#242633; border:2px solid #323548; border-radius:14px; }"
            "QFrame#poseCard:hover { border-color:#545a80; }")

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.pose_key, self.idx)


class EyesCanvas(QWidget):
    """显示抠好底（白底预览）的锚帧，拖框选左右眼。坐标 = 锚帧原始像素。"""
    boxesChanged = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pix: QPixmap | None = None
        self.iw = self.ih = 1
        self.boxes: list[tuple[float, float, float, float]] = []
        self.drag_from = None
        self.drag_now = None
        self.setMinimumSize(460, 460)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

    def set_image(self, im: Image.Image, pix: QPixmap | None = None):
        self.iw, self.ih = im.size
        # 白底合成，便于看清眼睛位置
        white = Image.new("RGBA", im.size, (255, 255, 255, 255))
        white.alpha_composite(im.convert("RGBA"))
        self.pix = pix or pil_to_pix(white)
        self.boxes.clear()
        self.update()

    def view(self):
        W, H = self.width(), self.height()
        pad = 16
        k = min((W - pad * 2) / max(self.iw, 1), (H - pad * 2 - 24) / max(self.ih, 1))
        w, h = self.iw * k, self.ih * k
        x, y = (W - w) / 2, (H - 24 - h) / 2
        return k, x, y

    def to_img(self, pos):
        k, x, y = self.view()
        ix = min(max((pos.x() - x) / max(k, 1e-6), 0.0), float(self.iw))
        iy = min(max((pos.y() - y) / max(k, 1e-6), 0.0), float(self.ih))
        return ix, iy

    def eyes(self):
        out = []
        for x0, y0, x1, y1 in self.boxes:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            rx = max((x1 - x0) / 2 / 1.15, 3)
            ry = max((y1 - y0) / 2 / 1.05, 3)
            out.append((int(cx), int(cy + 1), int(rx), int(ry)))
        return out

    def clear_boxes(self):
        self.boxes.clear()
        self.drag_from = self.drag_now = None
        self.boxesChanged.emit()
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.pix is not None:
            self.drag_from = self.to_img(e.position())
            self.drag_now = self.drag_from
            self.update()

    def mouseMoveEvent(self, e):
        if self.drag_from is not None:
            self.drag_now = self.to_img(e.position())
            self.update()

    def mouseReleaseEvent(self, e):
        if self.drag_from is None:
            return
        x1, y1 = self.to_img(e.position())
        x0, y0 = self.drag_from
        self.drag_from = self.drag_now = None
        box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        if box[2] - box[0] < 4 or box[3] - box[1] < 4:
            self.update()
            return
        if len(self.boxes) >= 2:                       # 第三个框替换离它最近的那个
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            d = [((b[0] + b[2]) / 2 - cx) ** 2 + ((b[1] + b[3]) / 2 - cy) ** 2
                 for b in self.boxes]
            self.boxes[d.index(min(d))] = box
        else:
            self.boxes.append(box)
        self.boxesChanged.emit()
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor("#1b1c24"))
        k, x, y = self.view()
        w, h = self.iw * k, self.ih * k
        p.fillRect(int(x - 4), int(y - 4), int(w + 8), int(h + 8), QColor("#2c2f40"))
        if self.pix is not None:
            p.drawPixmap(int(x), int(y), int(w), int(h), self.pix)
        for b in self.boxes:
            r = (x + b[0] * k, y + b[1] * k, (b[2] - b[0]) * k, (b[3] - b[1]) * k)
            p.setPen(QPen(QColor("#5ad1a0"), 2))
            p.drawRect(int(r[0]), int(r[1]), int(r[2]), int(r[3]))
        if self.drag_from and self.drag_now:
            (a1, b1), (a2, b2) = self.drag_from, self.drag_now
            p.setPen(QPen(QColor("#f5c56b"), 2, Qt.PenStyle.DashLine))
            p.drawRect(int(x + min(a1, a2) * k), int(y + min(b1, b2) * k),
                       int(abs(a2 - a1) * k), int(abs(b2 - b1) * k))
        if not self.boxes:
            p.setPen(QColor("#9a9cb0"))
            p.setFont(QFont("Microsoft YaHei", 10))
            p.drawText(20, self.height() - 8, "在图上按住左键拖一个矩形，框住一只眼睛（含眼白）；框两只")
        p.end()


# ============================ 主窗口 ============================
class Workshop(QMainWindow):
    def __init__(self):
        super().__init__()
        load_fonts()
        self.setWindowTitle("Q 版桌宠工坊")
        self.resize(1120, 800)
        self.setStyleSheet(QSS)

        self.src_path: str | None = None
        self.tags: str = ""
        self.work_dir: Path | None = None
        self.cands: list[dict] = []
        self.cards: list[CandCard] = []
        self.sel_idx = 0
        self.anchor_rgba: Image.Image | None = None
        self.pet_dir: Path | None = None
        self.pet_name: str = ""
        self.pet_window: PetWindow | None = None
        self.chat_window: ChatWindow | None = None
        self._workers: list[FnWorker] = []
        self.pending_eyes = None
        self.pose_cands: dict[str, list[str]] = {}
        self.pose_sel: dict[str, str | None] = {"wave": None, "drag": None}
        self.pose_cards: list[PoseCard] = []
        self.pose_try = 0
        # 图像大模型 API 通道
        self.api_wave: list[str] = []
        self.api_sleep: str | None = None
        self.api_drag: str | None = None
        self.api_try = 0

        self._build()
        self._refresh_pets_combo()
        self._refresh_api_chip()
        QTimer.singleShot(200, self._start_default_pet)

    # ---------- 框架 ----------
    def _build(self):
        root = QWidget()
        self.setCentralWidget(root)
        v = QVBoxLayout(root)
        v.setContentsMargins(22, 16, 22, 16)
        v.setSpacing(12)

        # 顶栏
        top = QHBoxLayout()
        tcol = QVBoxLayout()
        tcol.setSpacing(2)
        h1 = QLabel("Q 版桌宠工坊")
        h1.setObjectName("h1")
        sub = QLabel("输入一张立绘 → 本地 SD 或图像大模型 API 生成 Q 版桌宠 → 显示在桌面 → 接入大模型，让 TA 用自己的形象特征陪你聊天")
        sub.setObjectName("muted")
        tcol.addWidget(h1)
        tcol.addWidget(sub)
        top.addLayout(tcol, 1)
        self.api_chip = QLabel()
        top.addWidget(self.api_chip)
        btn_api = QPushButton("API 设置")
        btn_api.clicked.connect(self.open_settings)
        top.addWidget(btn_api)
        v.addLayout(top)

        self.stack = QStackedWidget()
        v.addWidget(self.stack, 1)
        self.page_input = self._page_input()
        self.page_pick = self._page_pick()
        self.page_eyes = self._page_eyes()
        self.page_pose = self._page_pose()
        self.page_api = self._page_api()
        self.page_done = self._page_done()
        for pg in (self.page_input, self.page_pick, self.page_eyes, self.page_pose, self.page_api, self.page_done):
            self.stack.addWidget(pg)
        self.stack.setCurrentWidget(self.page_input)
        self._on_engine_changed(0)

    def _card(self):
        f = QFrame()
        f.setObjectName("card")
        return f

    # ---------- 第 1 页：选图 ----------
    def _page_input(self):
        page = QWidget()
        h = QHBoxLayout(page)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(14)

        left = self._card()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(18, 16, 18, 16)
        ll.setSpacing(10)
        t = QLabel("① 输入角色立绘")
        t.setObjectName("h2")
        ll.addWidget(t)

        self.drop = ImageDrop()
        self.drop.clicked.connect(self.choose_image)
        self.drop.dropped.connect(self.set_image)
        ll.addWidget(self.drop)

        self.img_info = QLabel("还没有选择图片")
        self.img_info.setObjectName("muted")
        self.img_info.setWordWrap(True)
        ll.addWidget(self.img_info)

        form = QGridLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(8)
        form.addWidget(QLabel("角色名"), 0, 0)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("给桌宠起个名字，如：小能")
        form.addWidget(self.name_edit, 0, 1, 1, 3)
        form.addWidget(QLabel("补充特征"), 1, 0)
        self.extra_edit = QLineEdit()
        self.extra_edit.setPlaceholderText("可选，如：amber eyes, gold eyes（用来补自动标签漏掉的瞳色/发饰）")
        form.addWidget(self.extra_edit, 1, 1, 1, 3)
        form.addWidget(QLabel("候选数量"), 2, 0)
        self.n_spin = QSpinBox()
        self.n_spin.setRange(2, 6)
        self.n_spin.setValue(4)
        form.addWidget(self.n_spin, 2, 1)
        form.addWidget(QLabel("生成模式"), 2, 2)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("站立骨架锁定（推荐）", "cnet")
        self.mode_combo.addItem("自由姿态（IP-Adapter）", "ip")
        form.addWidget(self.mode_combo, 2, 3)
        form.addWidget(QLabel("出图方式"), 3, 0)
        self.engine_combo = QComboBox()
        self.engine_combo.addItem("本地 SD（离线）", "local")
        self.engine_combo.addItem("大模型 API（Q版化 + 挥手 + 闭眼）", "api")
        self.engine_combo.setToolTip("API 模式：调用图像大模型把立绘 Q 版化，并生成 10 帧挥右手与 1 张闭眼睡眠图；\n"
                                     "跳跃沿用单图上下移动，拖拽沿用程序化倾斜。需在「API 设置」里配置图像模型。")
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        form.addWidget(self.engine_combo, 3, 1, 1, 3)
        form.setColumnStretch(1, 1)
        form.setColumnStretch(3, 1)
        ll.addLayout(form)

        self.engine_tip = QLabel("")
        self.engine_tip.setObjectName("muted")
        self.engine_tip.setWordWrap(True)
        ll.addWidget(self.engine_tip)

        row = QHBoxLayout()
        self.gen_btn = QPushButton("生成 Q 版候选 →")
        self.gen_btn.setObjectName("primary")
        self.gen_btn.setMinimumHeight(40)
        self.gen_btn.clicked.connect(self.start_generate)
        row.addWidget(self.gen_btn)
        ll.addLayout(row)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFixedHeight(104)
        self.log.setPlaceholderText("生成日志会显示在这里…")
        self.log.setStyleSheet("QPlainTextEdit { color:#a9acc2; font-size:12px; background:#181922; }")
        ll.addWidget(self.log)
        h.addWidget(left, 3)

        right = self._card()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(18, 16, 18, 16)
        rl.setSpacing(10)
        t2 = QLabel("已有桌宠")
        t2.setObjectName("h2")
        rl.addWidget(t2)
        tip2 = QLabel("之前生成过的桌宠保存在 data/pets 里，可以直接启动到桌面。")
        tip2.setObjectName("muted")
        tip2.setWordWrap(True)
        rl.addWidget(tip2)
        self.pets_combo = QComboBox()
        rl.addWidget(self.pets_combo)
        b1 = QPushButton("在桌面启动这只桌宠")
        b1.setObjectName("primary")
        b1.clicked.connect(self.launch_selected_pet)
        rl.addWidget(b1)
        b2 = QPushButton("启动并打开对话")
        b2.clicked.connect(lambda: self.launch_selected_pet(open_chat=True))
        rl.addWidget(b2)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("color:#323548;")
        rl.addWidget(line)

        tip3 = QLabel(
            "桌宠怎么玩\n"
            "• 左键按住：切换拖拽姿态，可拖动位置\n"
            "• 右键点桌宠：切换 挥手 / 跳跃 / 睡觉，或打开「聊天」\n"
            "• 托盘图标右键：显示/隐藏、退出\n"
            "• 90 秒无操作：自动进入睡眠\n\n"
            "对话前请先在右上角「API 设置」填入任意 OpenAI 兼容服务的 Base URL、API Key 和模型名。")
        tip3.setObjectName("muted")
        tip3.setWordWrap(True)
        tip3.setAlignment(Qt.AlignmentFlag.AlignTop)
        rl.addWidget(tip3, 1)
        h.addWidget(right, 2)
        return page

    # ---------- 第 2 页：挑锚帧 ----------
    def _page_pick(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(10)
        t = QLabel("② 挑一张最像原图的 Q 版锚帧")
        t.setObjectName("h2")
        v.addWidget(t)
        tip = QLabel("后续所有动作都由这一张图几何派生，选错角色就全错——看一眼原图，点最像的那张（双击直接下一步）。")
        tip.setObjectName("muted")
        v.addWidget(tip)

        self.pick_scroll = QScrollArea()
        self.pick_scroll.setWidgetResizable(True)
        holder = QWidget()
        self.pick_grid = QGridLayout(holder)
        self.pick_grid.setContentsMargins(4, 6, 4, 6)
        self.pick_grid.setSpacing(12)
        self.pick_scroll.setWidget(holder)
        v.addWidget(self.pick_scroll, 1)

        row = QHBoxLayout()
        self.pick_back_btn = QPushButton("← 重新选图 / 再生成")
        self.pick_back_btn.setObjectName("ghost")
        self.pick_back_btn.clicked.connect(lambda: self.stack.setCurrentWidget(self.page_input))
        row.addWidget(self.pick_back_btn)
        row.addStretch(1)
        self.pick_skip_btn = QPushButton("跳过闭眼，直接用这张生成")
        self.pick_skip_btn.clicked.connect(lambda: self.confirm_pick(skip_eyes=True))
        row.addWidget(self.pick_skip_btn)
        self.pick_next_btn = QPushButton("下一步：框眼睛 →")
        self.pick_next_btn.setObjectName("primary")
        self.pick_next_btn.clicked.connect(lambda: self.confirm_pick(skip_eyes=False))
        row.addWidget(self.pick_next_btn)
        v.addLayout(row)
        return page

    # ---------- 第 3 页：框眼睛 ----------
    def _page_eyes(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(10)
        t = QLabel("③ 框住左右眼，做闭眼睡眠帧")
        t.setObjectName("h2")
        v.addWidget(t)
        tip = QLabel("在图上拖两个矩形框住左右眼（含眼白），右侧实时预览闭眼效果；拖第三个框会替换离它最近的那个。"
                     "刘海挡住眼睛、预览不好看？点「不闭眼，直接生成」即可。")
        tip.setObjectName("muted")
        tip.setWordWrap(True)
        v.addWidget(tip)

        body = QHBoxLayout()
        body.setSpacing(14)
        self.eyes_canvas = EyesCanvas()
        self.eyes_canvas.boxesChanged.connect(self._on_boxes_changed)
        body.addWidget(self.eyes_canvas, 3)

        side = self._card()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(16, 14, 16, 14)
        sl.setSpacing(10)
        pl = QLabel("闭眼预览（局部放大）")
        pl.setObjectName("title")
        sl.addWidget(pl)
        self.eye_preview = QLabel("框好两只眼睛后\n这里出预览")
        self.eye_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.eye_preview.setFixedSize(250, 250)
        self.eye_preview.setStyleSheet("QLabel { background:#1b1c24; border:1px solid #323548; border-radius:10px; color:#8f92a8; }")
        sl.addWidget(self.eye_preview, 0, Qt.AlignmentFlag.AlignCenter)
        self.eye_status = QLabel("已框 0 / 2 只眼")
        self.eye_status.setObjectName("muted")
        sl.addWidget(self.eye_status)
        sl.addStretch(1)

        rebox = QPushButton("清空重框")
        rebox.setObjectName("ghost")
        rebox.clicked.connect(self.eyes_canvas.clear_boxes)
        sl.addWidget(rebox)
        back = QPushButton("← 重选锚帧")
        back.setObjectName("ghost")
        back.clicked.connect(lambda: self.stack.setCurrentWidget(self.page_pick))
        sl.addWidget(back)
        self.ai_pose_chk = QCheckBox("用模型以这张 Q 版图为基准\n重画挥手 / 拖拽姿势（可挑选）")
        self.ai_pose_chk.setChecked(True)
        self.ai_pose_chk.setToolTip("img2img + ControlNet 骨架以锚帧为 init 重画姿势，约多花 40 秒；\n"
                                    "下一页可以逐张挑选，不满意也能退回「同一张图形变」。")
        self.ai_pose_chk.setStyleSheet("QCheckBox { font-size:12px; color:#c9cbe0; spacing:6px; }")
        sl.addWidget(self.ai_pose_chk)
        noeye = QPushButton("不闭眼，直接生成")
        noeye.clicked.connect(lambda: self.finish_build(use_eyes=False))
        sl.addWidget(noeye)
        self.build_btn = QPushButton("生成桌宠并显示")
        self.build_btn.setObjectName("primary")
        self.build_btn.setMinimumHeight(40)
        self.build_btn.clicked.connect(lambda: self.finish_build(use_eyes=True))
        sl.addWidget(self.build_btn)
        body.addWidget(side, 1)
        v.addLayout(body, 1)
        return page

    # ---------- 第 4 页：挑挥手 / 拖拽姿势 ----------
    def _page_pose(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)
        t = QLabel("④ 挑选挥手 / 拖拽姿势")
        t.setObjectName("h2")
        v.addWidget(t)
        tip = QLabel("候选由模型以刚选的 Q 版锚帧为参考重画（img2img + ControlNet 骨架）：能真的抬起手挥手、"
                     "身体倾斜悬空；但模型可能改动袖口/裙摆等细节。逐张对比后挑最像的，"
                     "或选「原图摆动」退回同一张图形变。选中即可生成。")
        tip.setObjectName("muted")
        tip.setWordWrap(True)
        v.addWidget(tip)

        self.pose_status = QLabel("正在准备…")
        self.pose_status.setStyleSheet("color:#f5c56b; font-size:12px;")
        v.addWidget(self.pose_status)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        holder = QWidget()
        self.pose_lay = QVBoxLayout(holder)
        self.pose_lay.setContentsMargins(4, 4, 4, 4)
        self.pose_lay.setSpacing(10)
        self.wave_title = QLabel("挥手姿势")
        self.wave_title.setObjectName("title")
        self.pose_lay.addWidget(self.wave_title)
        self.wave_row = QHBoxLayout()
        self.wave_row.setSpacing(12)
        self.pose_lay.addLayout(self.wave_row)
        self.drag_title = QLabel("拖拽姿势")
        self.drag_title.setObjectName("title")
        self.pose_lay.addWidget(self.drag_title)
        self.drag_row = QHBoxLayout()
        self.drag_row.setSpacing(12)
        self.pose_lay.addLayout(self.drag_row)
        self.pose_lay.addStretch(1)
        scroll.setWidget(holder)
        v.addWidget(scroll, 1)

        row = QHBoxLayout()
        back = QPushButton("← 重选眼睛")
        back.setObjectName("ghost")
        back.clicked.connect(lambda: self.stack.setCurrentWidget(self.page_eyes))
        row.addWidget(back)
        self.regen_pose_btn = QPushButton("重新生成姿势候选")
        self.regen_pose_btn.setObjectName("ghost")
        self.regen_pose_btn.clicked.connect(self._regen_pose)
        row.addWidget(self.regen_pose_btn)
        row.addStretch(1)
        self.pose_skip_btn = QPushButton("都用原图摆动")
        self.pose_skip_btn.setObjectName("ghost")
        self.pose_skip_btn.clicked.connect(self._select_procedural)
        row.addWidget(self.pose_skip_btn)
        self.pose_ok_btn = QPushButton("确认并生成桌宠")
        self.pose_ok_btn.setObjectName("primary")
        self.pose_ok_btn.setMinimumHeight(40)
        self.pose_ok_btn.clicked.connect(self._confirm_pose)
        row.addWidget(self.pose_ok_btn)
        v.addLayout(row)
        return page

    # ---------- 第 4 页（API 通道）：生成挥手 10 帧 + 闭眼 ----------
    def _page_api(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(30, 24, 30, 24)
        v.setSpacing(12)
        t = QLabel("第 4 步 · 生成 API 动作（挥手 10 帧 + 闭眼 + 拖拽）")
        t.setObjectName("title")
        v.addWidget(t)
        self.api_status = QLabel("")
        self.api_status.setWordWrap(True)
        self.api_status.setObjectName("muted")
        v.addWidget(self.api_status)
        self.api_log = QPlainTextEdit()
        self.api_log.setReadOnly(True)
        self.api_log.setMaximumHeight(96)
        self.api_log.setPlaceholderText("这里显示图像模型 API 的调用进度…")
        v.addWidget(self.api_log)
        self.api_wave_row = QHBoxLayout()
        self.api_wave_row.setSpacing(8)
        self.api_wave_box = QWidget()
        self.api_wave_box.setLayout(self.api_wave_row)
        v.addWidget(self.api_wave_box)
        slp_row = QHBoxLayout()
        self.api_sleep_lbl = QLabel("（尚未生成）")
        self.api_sleep_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.api_sleep_lbl.setMinimumSize(110, 110)
        self.api_sleep_lbl.setStyleSheet("background: rgba(0,0,0,18); border-radius: 8px; font-size: 11px;")
        slp_row.addWidget(self.api_sleep_lbl)
        self.api_drag_lbl = QLabel("（尚未生成）")
        self.api_drag_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.api_drag_lbl.setMinimumSize(110, 110)
        self.api_drag_lbl.setStyleSheet("background: rgba(0,0,0,18); border-radius: 8px; font-size: 11px;")
        slp_row.addWidget(self.api_drag_lbl)
        self.api_sleep_info = QLabel(
            "左：闭眼睡眠图，抠图对齐后作为睡觉动作（慢呼吸伸缩）。\n"
            "右：拖拽姿势图——被从后拎起、四肢下垂的单图，左键拖拽时显示（播放时轻微倾斜）。")
        self.api_sleep_info.setObjectName("muted")
        self.api_sleep_info.setWordWrap(True)
        slp_row.addWidget(self.api_sleep_info, 1)
        v.addLayout(slp_row)
        row = QHBoxLayout()
        self.api_back_btn = QPushButton("← 重新生成 Q 版图")
        self.api_back_btn.setObjectName("ghost")
        self.api_back_btn.clicked.connect(lambda: self.stack.setCurrentWidget(self.page_pick))
        row.addWidget(self.api_back_btn)
        row.addStretch(1)
        self.api_regen_btn = QPushButton("重新生成动作")
        self.api_regen_btn.clicked.connect(self._regen_api_actions)
        row.addWidget(self.api_regen_btn)
        self.api_local_btn = QPushButton("不用 API 动作，直接生成")
        self.api_local_btn.clicked.connect(self._api_fallback)
        row.addWidget(self.api_local_btn)
        self.api_ok_btn = QPushButton("确认并生成桌宠 ✓")
        self.api_ok_btn.setObjectName("primary")
        self.api_ok_btn.setEnabled(False)
        self.api_ok_btn.clicked.connect(self._confirm_api)
        row.addWidget(self.api_ok_btn)
        v.addLayout(row)
        return page

    # ---------- 第 4 页：完成 ----------
    def _page_done(self):
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(12)

        top = self._card()
        tl = QHBoxLayout(top)
        tl.setContentsMargins(20, 16, 20, 16)
        tl.setSpacing(18)
        self.done_thumb = QLabel()
        self.done_thumb.setFixedSize(150, 200)
        self.done_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.done_thumb.setStyleSheet("QLabel { background:#1b1c24; border-radius:12px; }")
        tl.addWidget(self.done_thumb)
        col = QVBoxLayout()
        col.setSpacing(6)
        self.done_title = QLabel("桌宠已出现在桌面右下角")
        self.done_title.setObjectName("h1")
        col.addWidget(self.done_title)
        self.done_tip = QLabel(
            "左键按住拖动位置；右键点桌宠可切换 挥手 / 跳跃 / 睡觉，并打开「聊天」。\n"
            "关掉这个工坊窗口桌宠也会继续留在桌面上（托盘图标可退出）。")
        self.done_tip.setObjectName("muted")
        self.done_tip.setWordWrap(True)
        col.addWidget(self.done_tip)
        self.done_feat_state = QLabel("")
        self.done_feat_state.setWordWrap(True)
        self.done_feat_state.setObjectName("muted")
        col.addWidget(self.done_feat_state)
        tl.addLayout(col, 1)
        outer.addWidget(top)

        prof_card = self._card()
        pl = QVBoxLayout(prof_card)
        pl.setContentsMargins(20, 14, 20, 16)
        pl.setSpacing(6)
        hrow = QHBoxLayout()
        h2 = QLabel("角色形象特征档案（对话人设依据）")
        h2.setObjectName("h2")
        hrow.addWidget(h2)
        hrow.addStretch(1)
        self.btn_reextract = QPushButton("用视觉模型重新提取")
        self.btn_reextract.setObjectName("ghost")
        self.btn_reextract.clicked.connect(self.reextract_profile)
        hrow.addWidget(self.btn_reextract)
        btn_edit = QPushButton("编辑档案")
        btn_edit.setObjectName("ghost")
        btn_edit.clicked.connect(self.edit_profile)
        hrow.addWidget(btn_edit)
        pl.addLayout(hrow)
        self.prof_text = QLabel("")
        self.prof_text.setWordWrap(True)
        self.prof_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.prof_text.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.prof_text.setStyleSheet("font-size:13px; line-height:160%; padding:8px 4px;")
        pl.addWidget(self.prof_text, 1)
        outer.addWidget(prof_card, 1)

        row = QHBoxLayout()
        again = QPushButton("再做一个桌宠")
        again.setObjectName("ghost")
        again.clicked.connect(self.reset_flow)
        row.addWidget(again)
        row.addStretch(1)
        self.chat_btn = QPushButton("和 TA 聊天")
        self.chat_btn.setObjectName("primary")
        self.chat_btn.setMinimumHeight(42)
        self.chat_btn.setMinimumWidth(180)
        self.chat_btn.clicked.connect(lambda: self.open_chat())
        row.addWidget(self.chat_btn)
        outer.addLayout(row)
        return page

    # ======================= 第 1 页逻辑 =======================
    def _api(self) -> llm.Settings:
        return llm.load_settings()

    def _on_engine_changed(self, idx: int = 0):
        if not hasattr(self, "engine_tip"):
            return
        api = (self.engine_combo.currentData() or "local") == "api"
        s = self._api()
        if api:
            st = f"已配置（{s.image_model or '未填模型'}）" if s.image_ready else "尚未配置（点右上角「API 设置」填写图像模型）"
            self.engine_tip.setText(
                "API 模式：调用图像大模型把立绘 Q 版化 → 挑选 → 以 Q 版图为参考逐帧生成 10 帧挥右手 + 1 张闭眼睡眠图；"
                f"跳跃仍用单图上下移动，拖拽仍用程序化倾斜。图像 API：{st}")
            self.mode_combo.setEnabled(False)
            self.n_spin.setEnabled(False)
        else:
            self.engine_tip.setText(
                "本地 SD 模式：在本机用 SD1.5 + ControlNet 离线生成 Q 版候选，再框眼睛做几何闭眼；不联网、不消耗 API。")
            self.mode_combo.setEnabled(True)
            self.n_spin.setEnabled(True)
        if hasattr(self, "pick_next_btn"):
            self._apply_pick_labels()

    def _refresh_api_chip(self):
        s = self._api()
        parts = []
        if s.ready:
            parts.append(f"对话 {s.model}" + ("·视觉✓" if s.vision_ready else "·无视觉"))
        if s.image_ready:
            parts.append(f"图像 {s.image_model}")
        if parts:
            self.api_chip.setText("● API 已配置 · " + " · ".join(parts))
            self.api_chip.setStyleSheet("color:#5ad1a0; font-size:12px; padding-right:8px;")
        else:
            self.api_chip.setText("○ 未配置 API")
            self.api_chip.setStyleSheet("color:#f5c56b; font-size:12px; padding-right:8px;")
        self._on_engine_changed(self.engine_combo.currentIndex())

    def open_settings(self):
        dlg = SettingsDialog(self)
        if dlg.exec():
            self._refresh_api_chip()
            if self.chat_window is not None:
                self.chat_window._refresh_api_bar()

    def choose_image(self):
        p, _ = QFileDialog.getOpenFileName(self, "选择角色图片", "",
                                           "图片 (*.png *.jpg *.jpeg *.webp *.bmp)")
        if p:
            self.set_image(p)

    def set_image(self, path: str):
        try:
            im = Image.open(path)
        except Exception as e:
            self.img_info.setText(f"打不开这张图片：{e}")
            return
        self.src_path = path
        self.drop.set_image(path)
        issues = validate(im)
        name = Path(path).stem
        if not self.name_edit.text().strip():
            self.name_edit.setText(sanitize_id(name)[:10] or "桌宠")
        info = f"{Path(path).name}　{im.width}×{im.height}　{im.mode}"
        if issues:
            info += "\n注意：" + "；".join(issues)
            self.img_info.setStyleSheet("color:#f5c56b; font-size:12px;")
        else:
            self.img_info.setStyleSheet("color:#9a9cb0; font-size:12px;")
        self.img_info.setText(info)

    def _log(self, text: str):
        self.log.appendPlainText(text)
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def _spawn(self, fn, *args, **kwargs) -> FnWorker:
        w = FnWorker(fn, *args, **kwargs, parent=self)
        self._workers.append(w)
        w.finished.connect(lambda ww=w: self._workers.remove(ww) if ww in self._workers else None)
        return w

    def start_generate(self):
        if not self.src_path:
            self.img_info.setText("请先点击虚线框选择一张角色图片")
            self.img_info.setStyleSheet("color:#ff9b9b; font-size:12px;")
            return
        if any(w.isRunning() for w in self._workers):
            return
        name = self.name_edit.text().strip() or "桌宠"
        base_id = sanitize_id(name)
        self.work_dir = WORKSHOP_CACHE / f"{base_id}_{time.strftime('%H%M%S')}"
        self.pet_name = name
        self.cands = []
        self.sel_idx = 0
        self.gen_btn.setEnabled(False)
        self.gen_btn.setText("正在生成，请稍候…")
        self.log.clear()
        mode = self.mode_combo.currentData()
        n = int(self.n_spin.value())
        extra = self.extra_edit.text().strip()
        engine = self.engine_combo.currentData() or "local"
        if engine == "api":
            s = self._api()
            if not s.image_ready:
                self.gen_btn.setEnabled(True)
                self.gen_btn.setText("生成 Q 版候选 →")
                self._log("还没有配置图像模型 API：请点右上角「API 设置」填写图像 Base URL / API Key / 图像模型，"
                          "或把「出图方式」切回本地 SD。")
                QMessageBox.information(self, "提示", "还没有配置图像模型 API。\n请点右上角「API 设置」填写图像模型（如 doubao-seedream-5-5-261028），或把出图方式切回本地 SD。")
                return
            self._log(f"[1/3] 调用图像模型 API 将立绘 Q 版化：{Path(self.src_path).name} → {s.image_model}")
            w = self._spawn(imageapi.generate_q_candidate, self.src_path, self.work_dir, s,
                            progress=None, extra=extra)
        else:
            self._log(f"[1/3] 生成 Q 版候选：{Path(self.src_path).name} → {n} 张，模式 {mode}")
            w = self._spawn(generate_candidates, self.src_path, self.work_dir, n=n, extra=extra,
                            mode=mode, steps=28)
        w._kwargs["progress"] = w.log.emit
        w.log.connect(self._log)
        w.done.connect(self._on_generated)
        w.failed.connect(self._on_generate_failed)
        w.start()

    def _on_generate_failed(self, msg: str):
        self.gen_btn.setEnabled(True)
        self.gen_btn.setText("生成 Q 版候选 →")
        self._log(f"生成失败：{msg}")
        self.img_info.setText(f"生成失败：{msg}")
        self.img_info.setStyleSheet("color:#ff9b9b; font-size:12px;")

    def _on_generated(self, cands: list):
        self.gen_btn.setEnabled(True)
        self.gen_btn.setText("生成 Q 版候选 →")
        self.api_wave, self.api_sleep = [], None
        self.api_drag = None
        self._apply_pick_labels()
        self.cands = cands
        meta = {}
        try:
            meta = json.loads((self.work_dir / "gen_meta.json").read_text(encoding="utf-8"))
        except Exception:
            pass
        self.tags = meta.get("tags", "")
        self._log(f"[2/3] 得到 {len(cands)} 张候选")
        # 填候选网格
        while self.pick_grid.count():
            it = self.pick_grid.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self.cards = []
        self.pick_grid.setEnabled(True)
        cols = 3 if len(cands) > 4 else 2
        for i, c in enumerate(cands):
            card = CandCard(i, Path(c["path"]), c.get("score"))
            card.clicked.connect(self._select_cand)
            card.activated.connect(lambda idx: (self._select_cand(idx), self.confirm_pick(False)))
            self.pick_grid.addWidget(card, i // cols, i % cols, Qt.AlignmentFlag.AlignCenter)
            self.cards.append(card)
        self.pick_grid.setRowStretch((len(cands) + cols - 1) // cols, 1)
        self._select_cand(0)
        self.stack.setCurrentWidget(self.page_pick)

    def _select_cand(self, idx: int):
        self.sel_idx = idx
        for i, c in enumerate(self.cards):
            c.set_selected(i == idx)

    def _pets_meta(self, pet_dir: Path) -> dict | None:
        p = pet_dir / "meta.json"
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    # ======================= 第 2 页逻辑 =======================
    def _is_api(self) -> bool:
        return (self.engine_combo.currentData() or "local") == "api"

    def _apply_pick_labels(self):
        if self._is_api():
            self.pick_skip_btn.setVisible(False)
            self.pick_next_btn.setText("下一步：生成 API 动作 →")
        else:
            self.pick_skip_btn.setVisible(True)
            self.pick_next_btn.setText("下一步：框眼睛 →")

    def confirm_pick(self, skip_eyes: bool):
        if not self.cands:
            return
        self.pet_name = self.name_edit.text().strip() or "桌宠"
        if self._is_api():
            # API 通道不需要框眼睛：闭眼图由大模型生成
            self.pick_grid.setEnabled(False)
            cand_path = Path(self.cands[self.sel_idx]["path"])
            w = self._spawn(lambda p: matte_full(Image.open(p)), str(cand_path))
            w.done.connect(self._on_matted)
            w.failed.connect(lambda msg: (self.pick_grid.setEnabled(True),
                                          self._log(f"抠图失败：{msg}")))
            w.start()
            return
        if skip_eyes:
            self.anchor_rgba = None
            self.finish_build(use_eyes=False)
            return
        cand_path = Path(self.cands[self.sel_idx]["path"])
        # 抠图（完整画幅，眼睛坐标与候选图一致）
        self.pick_grid.setEnabled(False)
        w = self._spawn(lambda p: matte_full(Image.open(p)), str(cand_path))
        w.done.connect(self._on_matted)
        w.failed.connect(lambda msg: (self.pick_grid.setEnabled(True),
                                      self._log(f"抠图失败：{msg}")))
        w.start()

    def _on_matted(self, rgba: Image.Image):
        self.pick_grid.setEnabled(True)
        self.anchor_rgba = rgba
        if self._is_api():
            self.stack.setCurrentWidget(self.page_api)
            self._start_api_actions()
            return
        self.eyes_canvas.set_image(rgba)
        self.eye_status.setText("已框 0 / 2 只眼")
        self.eye_preview.setPixmap(QPixmap())
        self.eye_preview.setText("框好两只眼睛后\n这里出预览")
        self.stack.setCurrentWidget(self.page_eyes)

    def _on_boxes_changed(self):
        eyes = self.eyes_canvas.eyes()
        self.eye_status.setText(f"已框 {len(eyes)} / 2 只眼")
        if len(eyes) < 2 or self.anchor_rgba is None:
            self.eye_preview.setPixmap(QPixmap())
            self.eye_preview.setText("框好两只眼睛后\n这里出预览")
            return
        try:
            closed = close_eyes(self.anchor_rgba, eyes, feather=1)
        except Exception as e:
            self.eye_status.setText(f"预览失败：{e}")
            return
        xs = [b[0] for b in self.eyes_canvas.boxes] + [b[2] for b in self.eyes_canvas.boxes]
        ys = [b[1] for b in self.eyes_canvas.boxes] + [b[3] for b in self.eyes_canvas.boxes]
        sx, sy = max(xs) - min(xs), max(ys) - min(ys)
        x0 = int(max(min(xs) - sx * 0.25 - 12, 0))
        x1 = int(min(max(xs) + sx * 0.25 + 12, closed.width))
        y0 = int(max(min(ys) - sy * 0.45 - 12, 0))
        y1 = int(min(max(ys) + sy * 0.55 + 12, closed.height))
        face = closed.crop((x0, y0, x1, y1)).convert("RGB")
        self.eye_preview.setPixmap(rounded_pix(pil_to_pix(face), QSize(250, 250), radius=10, bg="#ffffff"))

    # ======================= 第 3 页逻辑 =======================
    def finish_build(self, use_eyes: bool):
        if self.anchor_rgba is None:
            # 跳过框眼：直接用候选图抠图
            if not self.cands:
                return
            cand_path = Path(self.cands[self.sel_idx]["path"])
            self.build_btn.setEnabled(False)
            w0 = self._spawn(matte_full, Image.open(cand_path))
            w0.done.connect(lambda rgba: self._proceed(rgba, None))
            w0.failed.connect(lambda msg: (self.build_btn.setEnabled(True),
                                           self.eye_status.setText(f"抠图失败：{msg}")))
            w0.start()
            return
        eyes = self.eyes_canvas.eyes() if (use_eyes and len(self.eyes_canvas.boxes) >= 2) else None
        self._proceed(self.anchor_rgba, eyes)

    def _proceed(self, anchor_rgba: Image.Image, eyes):
        """锚帧就绪后：勾了 AI 姿势就去生成/挑选挥手拖拽姿势，否则直接建桌宠。"""
        self.anchor_rgba = anchor_rgba
        self.pending_eyes = eyes
        if self.ai_pose_chk.isChecked():
            self._start_pose_gen()
        else:
            self._do_build(anchor_rgba, eyes, None)

    # ---------- 第 4 页逻辑：AI 姿势候选 ----------
    def _clear_layout(self, lay):
        while lay.count():
            it = lay.takeAt(0)
            if it.widget():
                it.widget().deleteLater()

    def _start_pose_gen(self):
        from pipeline.cnet import gen_pose_candidates       # 延迟导入：避免启动时就加载 torch/diffusers
        self.pose_cands = {}
        self.pose_sel = {"wave": None, "drag": None}
        self.stack.setCurrentWidget(self.page_pose)
        self._clear_layout(self.wave_row)
        self._clear_layout(self.drag_row)
        self.pose_cards = []
        self.pose_status.setText("正在用模型以 Q 版锚帧为参考重画挥手 / 拖拽姿势"
                                 "（首次需加载 ControlNet，约 40~70 秒）…")
        self.pose_status.setStyleSheet("color:#f5c56b; font-size:12px;")
        self.pose_ok_btn.setEnabled(False)
        self.pose_skip_btn.setEnabled(False)
        self.regen_pose_btn.setEnabled(False)
        w = self._spawn(gen_pose_candidates, self.anchor_rgba, self.work_dir,
                        seed_base=self.pose_try * 100)
        w._kwargs["progress"] = w.log.emit
        w.log.connect(lambda s: self.pose_status.setText(s))
        w.done.connect(self._on_pose_generated)
        w.failed.connect(self._on_pose_failed)
        w.start()

    def _on_pose_generated(self, result: dict):
        self.pose_cands = result or {}
        self.pose_status.setText("挑一张最像锚帧的挥手 / 拖拽姿势（默认选中第一张模型候选）；"
                                 "也可以选「原图摆动（最稳）」退回同图形变。")
        self.pose_status.setStyleSheet("color:#5ad1a0; font-size:12px;")
        self.pose_ok_btn.setEnabled(True)
        self.pose_skip_btn.setEnabled(True)
        self.regen_pose_btn.setEnabled(True)
        self._render_pose_rows(self.pose_cands)

    def _on_pose_failed(self, msg: str):
        self.pose_status.setText(f"模型姿势生成失败（不影响生成桌宠）：{msg}\n已退回「原图摆动」，可直接点「确认并生成桌宠」。")
        self.pose_status.setStyleSheet("color:#ff9b9b; font-size:12px;")
        self.pose_ok_btn.setEnabled(True)
        self.pose_skip_btn.setEnabled(True)
        self.regen_pose_btn.setEnabled(True)
        self._render_pose_rows({})

    def _render_pose_rows(self, cands: dict):
        self._clear_layout(self.wave_row)
        self._clear_layout(self.drag_row)
        self.pose_cards = []
        self.pose_sel = {"wave": None, "drag": None}
        specs = [
            ("wave", "wave_up", self.wave_row, "挥手姿势", self.wave_title),
            ("drag", "drag_lift", self.drag_row, "拖拽姿势", self.drag_title),
        ]
        for key, pose_name, row, title, title_lab in specs:
            paths = list((cands or {}).get(pose_name) or [])
            # 程序化形变卡（永远可用）
            card0 = PoseCard(key, -1, self.anchor_rgba, "原图摆动（最稳）")
            card0.clicked.connect(self._on_pose_card)
            row.addWidget(card0)
            self.pose_cards.append(card0)
            for i, p in enumerate(paths):
                try:
                    im = Image.open(p)
                except Exception:
                    continue
                card = PoseCard(key, i, im, f"模型候选 {i + 1}")
                card.clicked.connect(self._on_pose_card)
                row.addWidget(card)
                self.pose_cards.append(card)
            row.addStretch(1)
            title_lab.setVisible(True)
            # 默认选第一张模型候选；没有就选原图摆动
            if paths:
                self.pose_sel[key] = paths[0]
            else:
                self.pose_sel[key] = None
        self._update_pose_styles()

    def _on_pose_card(self, key: str, idx: int):
        if idx == -1:
            self.pose_sel[key] = None
        else:
            pose_name = "wave_up" if key == "wave" else "drag_lift"
            paths = self.pose_cands.get(pose_name) or []
            if 0 <= idx < len(paths):
                self.pose_sel[key] = paths[idx]
        self._update_pose_styles()

    def _select_procedural(self):
        self.pose_sel = {"wave": None, "drag": None}
        self._update_pose_styles()

    def _update_pose_styles(self):
        for c in self.pose_cards:
            if c.idx == -1:
                on = self.pose_sel.get(c.pose_key) is None
            else:
                pose_name = "wave_up" if c.pose_key == "wave" else "drag_lift"
                paths = self.pose_cands.get(pose_name) or []
                on = bool(0 <= c.idx < len(paths) and paths[c.idx] == self.pose_sel.get(c.pose_key))
            c.set_selected(on)

    def _regen_pose(self):
        if not self.anchor_rgba:
            return
        self.pose_try += 1
        self._start_pose_gen()

    def _confirm_pose(self):
        self.pose_ok_btn.setEnabled(False)
        self._do_build(self.anchor_rgba, self.pending_eyes, dict(self.pose_sel))

    # ---------- API 通道：挥手 10 帧 + 闭眼 ----------
    def _log_api(self, s: str):
        self.api_log.appendPlainText(s)

    def _start_api_actions(self):
        s = self._api()
        if not s.image_ready:
            self._on_api_actions_failed("图像 API 未配置：请点右上角「API 设置」填写图像模型/Key/地址")
            return
        n = 10
        self.api_wave, self.api_sleep = [], None
        self.api_drag = None
        self.api_log.clear()
        self._clear_layout(self.api_wave_row)
        tip = QLabel("正在生成…")
        tip.setObjectName("muted")
        self.api_wave_row.addWidget(tip)
        self.api_status.setText(
            f"正在调用图像模型（{s.image_model}）以 Q 版图为参考，逐帧生成 {n} 帧挥右手素材 + 1 张闭眼睡眠图"
            f" + 1 张拖拽姿势图（被从后拎起、四肢下垂）；共 {n + 2} 次请求，请耐心等待…")
        self.api_status.setStyleSheet("color:#f5c56b; font-size:12px;")
        self.api_ok_btn.setEnabled(False)
        self.api_regen_btn.setEnabled(False)
        self.api_local_btn.setEnabled(False)
        w = self._spawn(imageapi.generate_actions, self.anchor_rgba, self.work_dir, s, n=n, progress=None)
        w._kwargs["progress"] = w.log.emit
        w.log.connect(self._log_api)
        w.done.connect(self._on_api_actions)
        w.failed.connect(self._on_api_actions_failed)
        w.start()

    def _on_api_actions(self, result: dict):
        self.api_wave = list((result or {}).get("wave") or [])
        self.api_sleep = (result or {}).get("sleep")
        self.api_drag = (result or {}).get("drag")
        self.api_regen_btn.setEnabled(True)
        self.api_local_btn.setEnabled(True)
        self._sync_api_ok()
        self.api_status.setText(
            f"已生成：挥手素材 {len(self.api_wave)} 帧（打包时正放 + 倒放 = {len(self.api_wave) * 2} 帧一次完整挥手）"
            f" + 闭眼睡眠图 {'1 张' if self.api_sleep else '（无）'}"
            f" + 拖拽姿势图 {'1 张' if self.api_drag else '（无）'}。"
            "确认后将逐帧抠图对齐并打包进桌宠（跳跃沿用单图上下移动）。")
        self.api_status.setStyleSheet("color:#5ad1a0; font-size:12px;")
        self._render_api_results()

    def _sync_api_ok(self):
        self.api_ok_btn.setEnabled(bool(self.api_wave or self.api_sleep or self.api_drag))

    def _on_api_actions_failed(self, msg: str):
        self.api_regen_btn.setEnabled(True)
        self.api_local_btn.setEnabled(True)
        self._sync_api_ok()
        self.api_status.setText(
            f"API 动作生成失败：{msg}\n可以点「重新生成动作」再试，或点「不用 API 动作，直接生成」退回单锚帧程序化动作。")
        self.api_status.setStyleSheet("color:#ff9b9b; font-size:12px;")
        self._render_api_results(failed=msg)

    def _render_api_results(self, failed: str = ""):
        self._clear_layout(self.api_wave_row)
        thumbs = []
        for i, p in enumerate(self.api_wave):
            try:
                thumbs.append((i, Image.open(p).convert("RGB")))
            except Exception:
                continue
        if thumbs:
            for i, im in thumbs:
                lab = QLabel(str(i + 1))
                lab.setPixmap(rounded_pix(pil_to_pix(im), QSize(60, 60), radius=8, bg="#ffffff"))
                lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
                lab.setToolTip(f"挥右手第 {i + 1} 帧")
                self.api_wave_row.addWidget(lab)
        elif failed:
            note = QLabel("（动作帧尚未生成）")
            note.setObjectName("muted")
            self.api_wave_row.addWidget(note)
        self.api_wave_row.addStretch(1)
        if self.api_sleep and Path(self.api_sleep).exists():
            try:
                im = Image.open(self.api_sleep).convert("RGB")
                self.api_sleep_lbl.setPixmap(rounded_pix(pil_to_pix(im), QSize(104, 104), radius=8, bg="#ffffff"))
            except Exception:
                pass
        else:
            self.api_sleep_lbl.setPixmap(QPixmap())
            self.api_sleep_lbl.setText("（尚未生成）")
        if self.api_drag and Path(self.api_drag).exists():
            try:
                im = Image.open(self.api_drag).convert("RGB")
                self.api_drag_lbl.setPixmap(rounded_pix(pil_to_pix(im), QSize(104, 104), radius=8, bg="#ffffff"))
            except Exception:
                pass
        else:
            self.api_drag_lbl.setPixmap(QPixmap())
            self.api_drag_lbl.setText("（尚未生成）")

    def _regen_api_actions(self):
        if not self.anchor_rgba or any(w.isRunning() for w in self._workers):
            return
        self.api_try += 1
        self._start_api_actions()

    def _api_fallback(self):
        if not self.anchor_rgba or any(w.isRunning() for w in self._workers):
            return
        self.api_ok_btn.setEnabled(False)
        self._do_build(self.anchor_rgba, None, None)

    def _confirm_api(self):
        if not self.anchor_rgba or not (self.api_wave or self.api_sleep or self.api_drag):
            return
        self._do_build(self.anchor_rgba, None, None,
                       wave_frames=self.api_wave or None, sleep_src=self.api_sleep,
                       drag_src=self.api_drag)

    def _do_build(self, anchor_rgba: Image.Image, eyes, pose_src: dict | None = None,
                  wave_frames: list | None = None, sleep_src=None, drag_src=None):
        pet_id = unique_pet_id(sanitize_id(self.pet_name))
        self.build_btn.setEnabled(False)
        self.build_btn.setText("正在生成桌宠…")
        for b in (getattr(self, "api_ok_btn", None), getattr(self, "api_regen_btn", None),
                  getattr(self, "api_local_btn", None)):
            if b is not None:
                b.setEnabled(False)
        # 本地兜底档案先落盘（后续视觉模型成功再覆盖）
        try:
            prof = llm.local_profile(anchor_rgba, self.pet_name, self.tags)
        except Exception:
            prof = None
        w = self._spawn(build_from_anchor, anchor_rgba, pet_id, PETS, eyes=eyes,
                        display_name=self.pet_name, source=self.src_path or "",
                        pose_src=pose_src, wave_frames=wave_frames, sleep_src=sleep_src,
                        drag_src=drag_src)
        w.done.connect(lambda out: self._on_built(Path(out), prof))
        w.failed.connect(self._on_build_failed)
        w.start()

    def _on_build_failed(self, msg: str):
        self.build_btn.setEnabled(True)
        self.build_btn.setText("生成桌宠并显示")
        self.pose_ok_btn.setEnabled(True)
        self.api_regen_btn.setEnabled(True)
        self.api_local_btn.setEnabled(True)
        self._sync_api_ok()
        self._log(f"生成桌宠失败：{msg}")
        self.eye_status.setText(f"生成失败：{msg}")

    def _on_built(self, pet_dir: Path, local_prof):
        self.build_btn.setEnabled(True)
        self.build_btn.setText("生成桌宠并显示")
        self.pet_dir = pet_dir
        if local_prof is not None and llm.load_profile(pet_dir) is None:
            local_prof["name"] = self.pet_name
            llm.save_profile(pet_dir, local_prof)
        self._refresh_pets_combo(select=pet_dir.name)
        self.launch_pet(pet_dir, open_chat=False)
        self._show_done(pet_dir)
        self.stack.setCurrentWidget(self.page_done)
        # 有视觉模型就自动提取形象特征
        s = self._api()
        if s.vision_ready and self.src_path:
            self._extract_profile(pet_dir, self.src_path, self.pet_name, auto=True)

    # ======================= 第 4 页 =======================
    def _show_done(self, pet_dir: Path):
        self.pet_dir = pet_dir
        meta = self._pets_meta(pet_dir) or {}
        name = meta.get("name") or meta.get("id") or pet_dir.name
        self.done_title.setText(f"「{name}」已出现在桌面右下角")
        idle = pet_dir / "frames" / "idle_0.png"
        if idle.exists():
            im = Image.open(idle)
            self.done_thumb.setPixmap(rounded_pix(pil_to_pix(im), QSize(150, 200), radius=12, bg="#2a2d3d"))
        self._refresh_profile_ui()

    def _refresh_profile_ui(self):
        if not self.pet_dir:
            return
        prof = llm.ensure_profile(self.pet_dir)
        if prof.get("from_vision"):
            state = f"已由视觉模型提取（{prof.get('model') or '视觉模型'}）"
        else:
            if self._api().vision_ready:
                state = "当前是本地色卡估算版；可点右侧「用视觉模型重新提取」或直接手改。"
            else:
                state = "未配置视觉模型/API，当前是本地色卡估算版；配置 API 后可自动看图提取，或点「编辑档案」手动补充瞳色、服饰等细节。"
        self.done_feat_state.setText(state)
        lines = [
            f"称呼：{prof.get('name') or '（未填）'}",
            f"外形：{prof.get('appearance') or '（未填）'}",
            f"性格：{prof.get('personality') or '（未填）'}",
            f"口吻：{prof.get('speech_style') or '（未填）'}",
            f"口头禅：{prof.get('catchphrase') or '（未填）'}",
        ]
        self.prof_text.setText("\n".join(lines))
        self.btn_reextract.setEnabled(bool(self._api().vision_ready and self.pet_dir))

    def reextract_profile(self):
        if not self.pet_dir:
            return
        s = self._api()
        if not s.vision_ready:
            self.done_feat_state.setText("请先在右上角「API 设置」里填写 Base URL、API Key，以及视觉模型（或复用对话模型）。")
            self.open_settings()
            return
        meta = self._pets_meta(self.pet_dir) or {}
        # 原始图片优先：重新用制作时的源图；若找不到就用桌宠 idle 帧
        src = meta.get("source") or ""
        if not src or not Path(src).exists():
            src = str(self.pet_dir / "frames" / "idle_0.png")
        self._extract_profile(self.pet_dir, src, meta.get("name") or self.pet_dir.name, auto=False)

    def _extract_profile(self, pet_dir: Path, image_path: str, name: str, auto: bool):
        s = self._api()
        if not s.vision_ready:
            if not auto:
                self.done_feat_state.setText("未配置视觉模型。")
            self._refresh_profile_ui()
            return
        self.done_feat_state.setText("正在调用视觉模型观察角色形象，提取外形特征…")
        w = self._spawn(llm.describe_character, image_path, s, name_hint=name)
        w.done.connect(lambda prof, pd=pet_dir, nm=name: self._on_profile(pd, prof, nm, None))
        w.failed.connect(lambda msg, pd=pet_dir, nm=name: self._on_profile(pd, None, nm, msg))
        w.start()

    def _on_profile(self, pet_dir: Path, prof: dict | None, name: str, err: str | None):
        if pet_dir != self.pet_dir:
            return
        if prof is not None:
            prof["name"] = name                       # 用户起的名字优先
            llm.save_profile(pet_dir, prof)
            self._refresh_profile_ui()
        else:
            old = llm.load_profile(pet_dir) or {}
            self._refresh_profile_ui()
            self.done_feat_state.setText(
                f"视觉模型提取失败（已保留本地估算版）：{err}\n可检查 API 设置后点「用视觉模型重新提取」，或直接「编辑档案」。")

    def edit_profile(self):
        if not self.pet_dir:
            return
        dlg = ProfileDialog(self.pet_dir, self)
        if dlg.exec():
            self._refresh_profile_ui()

    def reset_flow(self):
        self.cands = []
        self.anchor_rgba = None
        self.work_dir = None
        self.pending_eyes = None
        self.pose_cands = {}
        self.pose_sel = {"wave": None, "drag": None}
        self.pose_try = 0
        self.api_wave = []
        self.api_sleep = None
        self.api_drag = None
        self.api_try = 0
        self.log.clear()
        self._on_engine_changed(self.engine_combo.currentIndex())
        self.stack.setCurrentWidget(self.page_input)

    # ======================= 桌宠 / 聊天 =======================
    def _refresh_pets_combo(self, select: str | None = None):
        self.pets_combo.clear()
        if PETS.exists():
            names = []
            for d in sorted(PETS.iterdir()):
                if d.is_dir() and self._pets_meta(d) is not None:
                    meta = self._pets_meta(d)
                    label = meta.get("name") or d.name
                    if label != d.name:
                        label = f"{label}（{d.name}）"
                    self.pets_combo.addItem(label, d.name)
                    names.append(d.name)
            if select and select in names:
                self.pets_combo.setCurrentIndex(names.index(select))
            elif "exusiai_stand" in names:
                self.pets_combo.setCurrentIndex(names.index("exusiai_stand"))

    def launch_selected_pet(self, open_chat: bool = False):
        name = self.pets_combo.currentData()
        if not name:
            return
        pet_dir = PETS / name
        self.launch_pet(pet_dir, open_chat=open_chat)
        self._show_done(pet_dir)
        self.stack.setCurrentWidget(self.page_done)

    def _start_default_pet(self):
        """启动时把当前 Q 版成品（exusiai_stand）先放上桌面，开箱即见。"""
        default = PETS / "exusiai_stand"
        if self.pet_window is None and (default / "meta.json").exists():
            try:
                self.launch_pet(default, open_chat=False)
            except Exception:
                traceback.print_exc()

    def launch_pet(self, pet_dir: Path, open_chat: bool = False):
        if self.pet_window is not None:
            try:
                self.pet_window.close()
                self.pet_window.deleteLater()
            except Exception:
                pass
            self.pet_window = None
        if self.chat_window is not None:
            try:
                self.chat_window.close()
                self.chat_window.deleteLater()
            except Exception:
                pass
            self.chat_window = None
        w = PetWindow(Path(pet_dir), on_chat=lambda: self.open_chat(pet_dir))
        w.show()
        self.pet_window = w
        if open_chat:
            QTimer.singleShot(150, lambda: self.open_chat(pet_dir))

    def open_chat(self, pet_dir: Path | None = None):
        pet_dir = Path(pet_dir or self.pet_dir or (PETS / self.pets_combo.currentData()))
        if self.chat_window is not None and self.chat_window.pet_dir == pet_dir:
            self.chat_window.show()
            self.chat_window.raise_()
            self.chat_window.activateWindow()
            return
        if self.chat_window is not None:
            self.chat_window.close()
            self.chat_window.deleteLater()
        cw = ChatWindow(pet_dir)
        cw.show()
        # 聊天窗放在桌面右下角、桌宠旁边
        scr = QApplication.primaryScreen().availableGeometry()
        cw.move(scr.right() - cw.width() - 40, scr.bottom() - cw.height() - 60)
        self.chat_window = cw

    def closeEvent(self, e):
        # 关闭工坊不退出桌宠（保留托盘），真正退出用桌宠右键菜单
        e.accept()