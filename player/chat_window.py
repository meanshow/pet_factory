"""桌宠对话窗口：流式调用大模型 API，以角色形象特征档案的人设回答。"""
from __future__ import annotations

import json
import time
from pathlib import Path

from PyQt6.QtCore import QSize, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFontMetrics, QPixmap
from PyQt6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton,
                             QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

from pipeline import llm
from player.dialogs import ProfileDialog, SettingsDialog
from player.ui_common import QSS, load_fonts, pil_to_pix, rounded_pix

BUBBLE_MAX_W = 330


class ChatWorker(QThread):
    delta = pyqtSignal(str)
    done = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, settings: llm.Settings, messages: list[dict], parent=None):
        super().__init__(parent)
        self.settings = settings
        self.messages = messages

    def run(self):
        acc = ""
        try:
            for piece in llm.chat(self.settings, self.messages):
                acc += piece
                self.delta.emit(acc)
            self.done.emit(acc)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(str(e) or e.__class__.__name__)


class Bubble(QFrame):
    def __init__(self, role: str, text: str, parent=None):
        super().__init__(parent)
        self.role = role
        self.setMaximumWidth(BUBBLE_MAX_W)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Minimum)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        self.label = QLabel(text)
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.label.setStyleSheet("font-size: 13px; line-height: 150%;")
        lay.addWidget(self.label)
        self.set_style(role)
        self._fit()

    def _fit(self):
        """按文字宽度定气泡宽度（wordWrap 的 QLabel 在布局里 sizeHint 会缩成一团）。"""
        fm = QFontMetrics(self.label.font())
        br = fm.boundingRect(0, 0, BUBBLE_MAX_W - 28, 100000,
                             int(Qt.TextFlag.TextWordWrap), self.label.text() or " ")
        self.setFixedWidth(max(36, min(BUBBLE_MAX_W, br.width() + 30)))

    def set_style(self, role: str):
        self.role = role
        if role == "user":
            self.setStyleSheet("QFrame { background:#6c5ce7; border-radius:12px; }")
            self.label.setStyleSheet("font-size:13px; color:white;")
        elif role == "error":
            self.setStyleSheet("QFrame { background:#442830; border:1px solid #7a3b47; border-radius:12px; }")
            self.label.setStyleSheet("font-size:13px; color:#ffb9c0;")
        else:
            self.setStyleSheet("QFrame { background:#2c2f40; border:1px solid #3a3d52; border-radius:12px; }")
            self.label.setStyleSheet("font-size:13px; color:#e8e8ef;")

    def set_text(self, text: str):
        self.label.setText(text)
        self._fit()


class ChatWindow(QWidget):
    def __init__(self, pet_dir: Path | str, parent=None):
        super().__init__(parent)
        self.pet_dir = Path(pet_dir)
        self.meta = json.loads((self.pet_dir / "meta.json").read_text(encoding="utf-8"))
        self.profile = llm.ensure_profile(self.pet_dir)
        self.history = llm.load_history(self.pet_dir)
        self._worker: ChatWorker | None = None
        self._stream_bubble: Bubble | None = None
        self._pending_user: str | None = None

        self.setWindowTitle(f"和 {self.profile.get('name') or self.meta.get('id')} 聊天")
        load_fonts()
        self.setObjectName("chatRoot")
        self.setStyleSheet(QSS)
        self.resize(440, 620)
        self.setMinimumSize(380, 480)
        self._build()
        self._render_history()
        self._refresh_profile_bar()
        self._refresh_api_bar()

    # ---------- 界面 ----------
    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 顶部角色信息条
        bar = QFrame()
        bar.setObjectName("chatBar")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(14, 10, 14, 10)
        bl.setSpacing(10)
        self.avatar = QLabel()
        self.avatar.setFixedSize(46, 46)
        bl.addWidget(self.avatar)
        col = QVBoxLayout()
        col.setSpacing(2)
        self.name_label = QLabel()
        self.name_label.setObjectName("h2")
        self.desc_label = QLabel()
        self.desc_label.setObjectName("muted")
        self.desc_label.setWordWrap(False)
        col.addWidget(self.name_label)
        col.addWidget(self.desc_label)
        bl.addLayout(col, 1)
        btn_prof = QPushButton("特征档案")
        btn_prof.setObjectName("ghost")
        btn_prof.setToolTip("编辑桌宠对自己的外形、性格、口吻的认知")
        btn_prof.clicked.connect(self.edit_profile)
        bl.addWidget(btn_prof)
        btn_clear = QPushButton("清空")
        btn_clear.setObjectName("ghost")
        btn_clear.setToolTip("清空聊天记录")
        btn_clear.clicked.connect(self.clear_history)
        bl.addWidget(btn_clear)
        root.addWidget(bar)

        # API 状态条
        self.api_bar = QFrame()
        self.api_bar.setStyleSheet("QFrame { background:#3a2f1e; border-bottom:1px solid #5c4a2e; }")
        al = QHBoxLayout(self.api_bar)
        al.setContentsMargins(14, 6, 10, 6)
        self.api_label = QLabel("尚未配置大模型 API，暂时无法对话")
        self.api_label.setStyleSheet("color:#ffd08a; font-size:12px;")
        al.addWidget(self.api_label, 1)
        btn_api = QPushButton("去配置")
        btn_api.setObjectName("ghost")
        btn_api.clicked.connect(self.open_settings)
        al.addWidget(btn_api)
        root.addWidget(self.api_bar)

        # 消息区
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setStyleSheet("QScrollArea { background:#1b1c24; }")
        self.msg_host = QWidget()
        self.msg_host.setStyleSheet("background:#1b1c24;")
        self.msg_lay = QVBoxLayout(self.msg_host)
        self.msg_lay.setContentsMargins(14, 14, 14, 14)
        self.msg_lay.setSpacing(10)
        self.msg_lay.addStretch(1)
        self.scroll.setWidget(self.msg_host)
        root.addWidget(self.scroll, 1)

        # 输入区
        inp_bar = QFrame()
        inp_bar.setStyleSheet("QFrame { background:#20222d; border-top:1px solid #2f3245; }")
        il = QHBoxLayout(inp_bar)
        il.setContentsMargins(12, 10, 12, 12)
        il.setSpacing(8)
        self.input = QLineEdit()
        self.input.setPlaceholderText("和 TA 说点什么…（Enter 发送）")
        self.input.returnPressed.connect(self.send)
        il.addWidget(self.input, 1)
        self.send_btn = QPushButton("发送")
        self.send_btn.setObjectName("primary")
        self.send_btn.clicked.connect(self.send)
        il.addWidget(self.send_btn)
        root.addWidget(inp_bar)

    def _refresh_profile_bar(self):
        name = self.profile.get("name") or self.meta.get("id")
        self.setWindowTitle(f"和 {name} 聊天")
        self.name_label.setText(name)
        app = self.profile.get("appearance", "").replace("\n", " ")
        self.desc_label.setText(app if len(app) <= 24 else app[:24] + "…")
        self.desc_label.setToolTip(app)
        idle = self.pet_dir / "frames" / "idle_0.png"
        if idle.exists():
            from PIL import Image
            pm = pil_to_pix(Image.open(idle))
            self.avatar.setPixmap(rounded_pix(pm, QSize(46, 46), radius=23, bg="#33364a"))

    def _refresh_api_bar(self):
        s = llm.load_settings()
        self.api_bar.setVisible(not s.ready)

    # ---------- 消息渲染 ----------
    def _add_bubble(self, role: str, text: str) -> Bubble:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        b = Bubble(role, text)
        if role == "user":
            row.addStretch(1)
            row.addWidget(b)
        else:
            row.addWidget(b)
            row.addStretch(1)
        self.msg_lay.insertLayout(self.msg_lay.count() - 1, row)
        self._scroll_bottom()
        return b

    def _render_history(self):
        if self.history:
            for m in self.history[-40:]:
                self._add_bubble("user" if m["role"] == "user" else "assistant", m["content"])
        else:
            hello = self.profile.get("catchphrase") or "你好呀！"
            self._add_bubble(
                "assistant",
                f"{hello}\n我是{self.profile.get('name') or '你的桌宠'}～可以问我关于我的发色、瞳色、衣服，或者陪你随便聊聊。")
        self._scroll_bottom()

    def _clear_bubbles(self):
        while self.msg_lay.count() > 1:
            item = self.msg_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
            elif item.layout() is not None:
                lay = item.layout()
                while lay.count():
                    c = lay.takeAt(0)
                    if c.widget():
                        c.widget().deleteLater()
                lay.deleteLater()

    def _scroll_bottom(self):
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(30, lambda: self.scroll.verticalScrollBar().setValue(
            self.scroll.verticalScrollBar().maximum()))

    # ---------- 交互 ----------
    def open_settings(self):
        dlg = SettingsDialog(self)
        if dlg.exec():
            self._refresh_api_bar()

    def edit_profile(self):
        dlg = ProfileDialog(self.pet_dir, self)
        if dlg.exec():
            self.profile = llm.ensure_profile(self.pet_dir)
            self._refresh_profile_bar()

    def clear_history(self):
        if self._worker is not None and self._worker.isRunning():
            return
        self.history = []
        llm.save_history(self.pet_dir, [])
        self._clear_bubbles()
        self._render_history()

    def send(self):
        if self._worker is not None and self._worker.isRunning():
            return
        text = self.input.text().strip()
        if not text:
            return
        s = llm.load_settings()
        if not s.ready:
            self._add_bubble("error", "还没有配置大模型 API。点上方「去配置」填写 Base URL、API Key 和模型名后再聊。")
            self.open_settings()
            return
        self.input.clear()
        self._add_bubble("user", text)
        self._pending_user = text
        self.send_btn.setEnabled(False)
        self._stream_bubble = self._add_bubble("assistant", "…")
        msgs = llm.build_messages(self.profile, self.history, text)
        self._worker = ChatWorker(s, msgs, parent=self)
        self._worker.delta.connect(self._on_delta)
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_delta(self, acc: str):
        if self._stream_bubble is not None:
            self._stream_bubble.set_text(acc)
            self._scroll_bottom()

    def _on_done(self, acc: str):
        self.send_btn.setEnabled(True)
        if self._pending_user is not None:
            self.history.append({"role": "user", "content": self._pending_user})
            self.history.append({"role": "assistant", "content": acc})
            self._pending_user = None
            llm.save_history(self.pet_dir, self.history)
        if self._stream_bubble is not None:
            self._stream_bubble.set_text(acc or "（空回复）")
        self._stream_bubble = None
        self.input.setFocus()

    def _on_failed(self, msg: str):
        self.send_btn.setEnabled(True)
        # 已流式吐出的半句保留，整条气泡转为错误样式并附上原因
        cur = self._stream_bubble
        self._stream_bubble = None
        self._pending_user = None
        if cur is not None and cur.label.text().strip() not in ("", "…"):
            cur.set_style("error")
            cur.set_text(f"{cur.label.text()}\n\n[中断] {msg}")
        elif cur is not None:
            cur.set_style("error")
            cur.set_text(f"调用失败：{msg}")
        else:
            self._add_bubble("error", f"调用失败：{msg}")

    def closeEvent(self, e):
        super().closeEvent(e)