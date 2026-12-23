"""桌宠播放器：透明窗口 + 帧动画 + 交互状态机（PyQt6）。

运行：
    python main.py --pet data/pets/<id> [--height 200] [--stats]

播放层要点（P1 优化）：
  1. QElapsedTimer 取真实 dt，动画推进不随定时器抖动漂移
  2. 16ms + PreciseTimer 取样，动作 fps 决定换帧节奏
  3. 窗口 mask 按“动作”缓存（动作内不变），不再逐帧 setMask
  4. 帧间 120ms 交叉淡入，消除两帧循环的硬切闪烁
  5. 帧预先按 dpr 缩放，绘制只做摆位
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QElapsedTimer, QPoint, QPointF, QRectF, QTimer, Qt
from PyQt6.QtGui import (QAction, QBitmap, QIcon, QImage, QPainter, QPixmap,
                         QRegion, QTransform)
from PyQt6.QtWidgets import QApplication, QMenu, QSystemTrayIcon, QWidget

DISPLAY_HEIGHT = 200  # 桌面上宠物显示高度（像素）
FADE = 0.12           # 帧间交叉淡入时长上限（秒）
FADE_RATIO = 0.45     # 叠化时长最多占帧间隔的多少（必须 <1，否则淡入没走完就换帧 → 半透明闪烁）
FADE_IOU = 0.75       # 两帧轮廓重合度高于此值才叠化（否则硬切，避免双影闪光）
CLICK_GAP = 0.35      # 两次手动交互的最小间隔（秒）


class Animator:
    """动作 → 帧序列的推进器，带一次性和循环两种模式。"""

    def __init__(self, actions: dict):
        self.actions = actions
        self.name = self.default = "idle" if "idle" in actions else next(iter(actions))
        self.idx = 0
        self.acc = 0.0
        self.finished = False

    def play(self, name: str, force: bool = False):
        if name not in self.actions:
            return
        if name == self.name and not force:
            return
        self.name = name
        self.idx = 0
        self.acc = 0.0
        self.finished = False

    def tick(self, dt: float) -> bool:
        """返回当前帧是否变化。"""
        act = self.actions[self.name]
        self.acc += dt
        interval = 1.0 / act["fps"]
        changed = False
        while self.acc >= interval:
            self.acc -= interval
            if self.idx + 1 < len(act["frames"]):
                self.idx += 1
                changed = True
            elif act["loop"]:
                self.idx = 0
                changed = True
            else:
                self.finished = True
                self.play(self.default)
                return True
        return changed

    @property
    def current_file(self) -> str:
        return self.actions[self.name]["frames"][self.idx]


class PetWindow(QWidget):
    def __init__(self, pet_dir: Path, scale: float | None = None, stats: bool = False,
                 on_chat=None):
        super().__init__()
        self.pet_dir = pet_dir
        self.on_chat = on_chat
        self.meta = json.loads((pet_dir / "meta.json").read_text(encoding="utf-8"))
        self.anim = Animator(self.meta["actions"])

        cw, ch = self.meta["canvas"]
        k = scale or (DISPLAY_HEIGHT / ch)
        self.dpr = self.devicePixelRatioF()
        self.w, self.h = round(cw * k), round(ch * k)

        self.setWindowFlags(Qt.WindowType.FramelessWindowHint
                            | Qt.WindowType.WindowStaysOnTopHint
                            | Qt.WindowType.Tool
                            | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setMouseTracking(True)
        self.resize(self.w, self.h)

        self.pix_cache: dict[str, QPixmap] = {}
        self.mask_cache: dict[str, QRegion] = {}
        self.alpha_cache: dict[str, np.ndarray] = {}
        self.iou_cache: dict[tuple[str, str], float] = {}
        self._load_frames(k)
        self._build_global_mask()   # 启动时算一次，运行时永不重设 → 不再闪

        # 交叉淡入状态
        self._fade_from: QPixmap | None = None
        self._fade_t0 = 0.0
        self._fade_dur = FADE

        self.t0 = time.perf_counter()
        self._press_pos: QPoint | None = None
        self._win_pos: QPoint | None = None
        self._dragged = False
        self._last_interaction = time.time()
        self._idle_since = time.time()
        self._busy_until = 0.0
        self._last_action_t = 0.0
        self._pending: str | None = None

        # 真实时间步进
        self._clock = QElapsedTimer()
        self._clock.start()
        self.timer = QTimer(self, interval=16)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._on_tick)
        self.timer.start()

        # 只有配了 blink 动作才启动眨眼定时器（没有就完全不眨眼）
        if "blink" in self.meta["actions"]:
            self.blink_timer = QTimer(self)
            self.blink_timer.setSingleShot(True)
            self.blink_timer.timeout.connect(self._maybe_blink)
            self._schedule_blink()
        else:
            self.blink_timer = None

        # 性能统计
        self._stats = stats
        self._fps_n = 0
        self._fps_t = time.perf_counter()
        self._dt_max = 0.0
        self._dt_sum = 0.0
        self._dt_n = 0
        self._switches = 0

        self._place_bottom_right()
        self._build_tray()

    # ---------- 资源 ----------
    def _load_frames(self, k: float):
        for name, act in self.meta["actions"].items():
            for f in act["frames"]:
                p = self.pet_dir / "frames" / f
                pm = QPixmap(str(p))
                pm = pm.scaled(round(pm.width() * k * self.dpr),
                               round(pm.height() * k * self.dpr),
                               Qt.AspectRatioMode.KeepAspectRatio,
                               Qt.TransformationMode.SmoothTransformation)
                pm.setDevicePixelRatio(self.dpr)
                self.pix_cache[f] = pm

    def _region_for(self, file: str) -> QRegion:
        if file in self.mask_cache:
            return self.mask_cache[file]
        img = self.pix_cache[file].toImage().scaled(
            self.w, self.h,
            Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.FastTransformation)
        bm = QBitmap.fromImage(img.createAlphaMask())
        r = QRegion(bm)
        self.mask_cache[file] = r
        return r

    def _alpha_of(self, file: str) -> np.ndarray:
        if file in self.alpha_cache:
            return self.alpha_cache[file]
        img = self.pix_cache[file].toImage().convertToFormat(QImage.Format.Format_RGBA8888)
        ptr = img.constBits()
        ptr.setsize(img.sizeInBytes())
        arr = np.frombuffer(ptr, np.uint8).reshape(img.height(), img.width(), 4)
        a = arr[:, :, 3] > 24
        self.alpha_cache[file] = a
        return a

    def _iou(self, a: str, b: str) -> float:
        key = (a, b) if a <= b else (b, a)
        if key in self.iou_cache:
            return self.iou_cache[key]
        ma, mb = self._alpha_of(a), self._alpha_of(b)
        u = np.logical_or(ma, mb).sum()
        v = float(np.logical_and(ma, mb).sum() / u) if u else 0.0
        self.iou_cache[key] = v
        return v

    def _build_global_mask(self):
        """全部帧轮廓的并集：窗口区域固定，点击范围稳定，避免逐帧/逐动作重设窗口闪烁。"""
        r = QRegion()
        for f in self.pix_cache:
            r = r.united(self._region_for(f))
        self.setMask(r)
        self._mask_owner = "all"

    def _place_bottom_right(self):
        scr = self.screen().availableGeometry()
        self.move(scr.right() - self.w - 40, scr.bottom() - self.h - 10)

    # ---------- 主循环 ----------
    def _on_tick(self):
        dt = self._clock.restart() / 1000.0
        dt = min(dt, 0.05)  # 卡顿后不追赶，避免一次跳多帧
        prev = self.anim.current_file
        prev_action = self.anim.name

        if self._stats:
            self._dt_sum += dt
            self._dt_n += 1
            self._dt_max = max(self._dt_max, dt)

        if self.anim.tick(dt):
            cur = self.anim.current_file
            same_action = prev_action == self.anim.name
            if cur != prev:
                self._switches += 1
                # 只有同一动作内、且两帧轮廓高度重合才叠化；换动作/差别大三律硬切
                act = self.anim.actions[self.anim.name]
                intv = 1.0 / max(1e-3, float(act["fps"]))
                if (same_action and act.get("fade", True)
                        and self._iou(prev, cur) >= FADE_IOU):
                    # 淡入必须明显短于帧间隔，否则淡没走完就换下一帧 → 整段呈半透明忽明忽暗
                    self._fade_dur = min(FADE, intv * FADE_RATIO)
                    self._fade_from = self.pix_cache.get(prev)
                    self._fade_t0 = time.perf_counter()
                else:
                    self._fade_from = None

        if self.anim.name != prev_action:
            if self.anim.name == "idle":
                self._idle_since = time.perf_counter()
                if self._pending:                    # 播完立刻接上排队的点击
                    n, self._pending = self._pending, None
                    self._last_action_t = 0.0
                    self.play_manual(n)

        if time.time() - self._last_interaction > 90 and self.anim.name != "drag":
            self.anim.play("sleep")

        self.update()

        if self._stats:
            self._fps_n += 1
            el = time.perf_counter() - self._fps_t
            if el >= 1.0:
                print(f"[fps] 渲染 {self._fps_n / el:5.1f}/s | "
                      f"dt 均 {self._dt_sum / max(self._dt_n, 1) * 1000:5.2f}ms "
                      f"峰 {self._dt_max * 1000:5.2f}ms | 换帧 {self._switches} 次 | "
                      f"动作 {self.anim.name}", flush=True)
                self._fps_n = 0
                self._fps_t = time.perf_counter()
                self._dt_sum = self._dt_n = 0
                self._dt_max = 0.0

    # ---------- 动作调度 ----------
    def _duration(self, name: str) -> float:
        act = self.meta["actions"][name]
        return len(act["frames"]) / float(act["fps"]) if not act["loop"] else 0.0

    def play_manual(self, name: str) -> bool:
        """用户点击触发的动作：节流 + 一次性动作播放期间不被打断，避免动作连环切。"""
        now = time.perf_counter()
        if now < self._busy_until:
            self._pending = name            # 正在播，排队一次，播完立刻接
            return False
        if now - self._last_action_t < CLICK_GAP:
            return False
        self._last_action_t = now
        self.anim.play(name, force=True)
        self._fade_from = None
        self._busy_until = now + self._duration(name)
        return True

    def _schedule_blink(self):
        if self.blink_timer is not None:
            self.blink_timer.start(random.randint(3500, 8000))

    def _maybe_blink(self):
        now = time.perf_counter()
        # 只有稳定待机、且刚交互过不算，才眨眼
        if (self.anim.name == "idle" and "blink" in self.meta["actions"]
                and now - self._idle_since > 1.2
                and time.time() - self._last_interaction > 2.5
                and now >= self._busy_until):
            self.anim.play("blink", force=True)
            self._busy_until = now + self._duration("blink")
        self._schedule_blink()

    # ---------- 绘制 ----------
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        t = time.perf_counter() - self.t0
        # 单帧动作：呼吸由这里的伸缩 + 浮动承担（多帧动作同样叠加，更柔）
        # 每个动作可用 meta 里的 breath_period / breath_amp 覆写：睡姿更慢更深，站立保持默认
        act = self.anim.actions[self.anim.name]
        period = float(act.get("breath_period", 3.4))
        amp = float(act.get("breath_amp", 1.0))
        phase = math.sin(t * 2 * math.pi / period)
        bob = phase * self.w * 0.010 * amp     # 整体上下浮动
        breath = 1.0 + phase * 0.018 * amp     # 纵向呼吸伸缩（胸腔起伏）
        rise = 1.0 - phase * 0.006 * amp       # 横向轻微收放，避免"整体放大"

        ax, ay = self.meta["anchors"]["feet"]
        tr = QTransform()
        tr.translate(self.w * ax, self.h * ay)
        tr.scale(rise, breath)
        tr.translate(-self.w * ax, -self.h * ay)
        tr.translate(0, bob)
        p.setTransform(tr)

        cur = self.pix_cache[self.anim.current_file]
        alpha = 1.0
        if self._fade_from is not None:
            alpha = min(1.0, (time.perf_counter() - self._fade_t0) / max(1e-3, self._fade_dur))
            if alpha >= 1.0:
                self._fade_from = None
            else:
                p.setOpacity(1.0 - alpha)
                p.drawPixmap(QRectF(0, 0, self.w, self.h), self._fade_from,
                             QRectF(self._fade_from.rect()))
        p.setOpacity(alpha)
        p.drawPixmap(QRectF(0, 0, self.w, self.h), cur, QRectF(cur.rect()))
        p.setOpacity(1.0)

    # ---------- 交互：左键=拖拽，右键=动作菜单 ----------
    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.RightButton:
            # 直接在这里弹菜单，不依赖平台是否派发 contextMenuEvent
            self._show_action_menu(e.globalPosition().toPoint())
            e.accept()
            return
        if e.button() != Qt.MouseButton.LeftButton:
            e.accept()
            return
        self._last_interaction = time.time()
        self._press_pos = e.globalPosition().toPoint()
        self._win_pos = self.pos()
        self._busy_until = 0.0
        self.anim.play("drag")
        self._fade_from = None
        e.accept()

    def mouseMoveEvent(self, e):
        if self._press_pos is None:
            return
        self.move(self._win_pos + (e.globalPosition().toPoint() - self._press_pos))
        e.accept()

    def mouseReleaseEvent(self, e):
        if self._press_pos is not None:
            self._press_pos = None
            self.anim.play("idle", force=True)
            self._fade_from = None
            self._idle_since = time.perf_counter()
        e.accept()

    def contextMenuEvent(self, e):
        """兜底：部分平台仍会派发该事件，这里不再重复弹菜单。"""
        e.accept()

    def _display_name(self) -> str:
        return self.meta.get("name") or self.meta.get("id") or self.pet_dir.name

    def _show_action_menu(self, gpos):
        menu = QMenu(self)
        if self.on_chat is not None:
            chat_a = menu.addAction(f"和 {self._display_name()} 聊天…")
            chat_a.triggered.connect(lambda: self.on_chat())
            menu.addSeparator()
        for name in self.meta["actions"]:
            label = ("▶ " if name == self.anim.name else "") + name
            act = menu.addAction(label)
            act.triggered.connect(lambda _=False, n=name: self.switch_action(n))
        menu.addSeparator()
        hide = menu.addAction("隐藏 / 显示")
        hide.triggered.connect(lambda: self.setVisible(not self.isVisible()))
        quit_a = menu.addAction("退出")
        quit_a.triggered.connect(QApplication.quit)
        menu.exec(gpos)

    def switch_action(self, name: str):
        """右键菜单切换动作：无视节流，直接切；一次性动作播完自动回 idle。"""
        now = time.perf_counter()
        self._last_interaction = time.time()
        self._pending = None
        self.anim.play(name, force=True)
        self._fade_from = None
        self._busy_until = now + self._duration(name)
        if name == "idle":
            self._idle_since = now

    # ---------- 托盘 ----------
    def _build_tray(self):
        icon = QPixmap(str(self.pet_dir / "frames" / self.anim.current_file)).scaled(
            64, 64, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.tray = QSystemTrayIcon(QIcon(icon), self)
        menu = QMenu()
        if self.on_chat is not None:
            chat_a = QAction(f"和 {self._display_name()} 聊天…", self)
            chat_a.triggered.connect(lambda: self.on_chat())
            menu.addAction(chat_a)
            menu.addSeparator()
        for name in self.meta["actions"]:
            a = QAction(name, self)
            a.triggered.connect(lambda _, n=name: self.anim.play(n, force=True))
            menu.addAction(a)
        menu.addSeparator()
        hide = QAction("隐藏 / 显示", self)
        hide.triggered.connect(lambda: self.setVisible(not self.isVisible()))
        menu.addAction(hide)
        quit_a = QAction("退出", self)
        quit_a.triggered.connect(QApplication.quit)
        menu.addAction(quit_a)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(
            lambda r: self.setVisible(not self.isVisible())
            if r == QSystemTrayIcon.ActivationReason.DoubleClick else None)
        self.tray.setToolTip(f"桌宠 · {self._display_name()}")
        self.tray.show()


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--pet", required=True)
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--stats", action="store_true", help="每秒打印渲染 fps / dt 抖动")
    a = ap.parse_args()

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    w = PetWindow(Path(a.pet), a.scale, stats=a.stats)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
