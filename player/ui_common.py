"""界面公共件：配色样式、PIL↔QPixmap、后台线程、图像圆角缩略图。"""
from __future__ import annotations

import traceback

from PIL import Image
from PyQt6.QtCore import QSize, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath, QPixmap

ACCENT = "#7c6cf5"
ACCENT_2 = "#5ad1a0"

QSS = """
* { font-family: "Microsoft YaHei", "微软雅黑", sans-serif; color: #e8e8ef; }
QWidget { background: transparent; }
QMainWindow, QDialog, QWidget#chatRoot { background: #1b1c24; }
QFrame#card { background: #242633; border-radius: 14px; border: 1px solid #323548; }
QFrame#chatBar { background: #242633; border-bottom: 1px solid #323548; }
QLabel#h1 { font-size: 22px; font-weight: 700; color: #ffffff; }
QLabel#h2 { font-size: 15px; font-weight: 600; color: #ffffff; }
QLabel#muted { color: #9a9cb0; font-size: 12px; }
QLabel#title { font-size: 13px; font-weight: 600; }
QPushButton {
    background: #2f3245; border: 1px solid #3d4159; border-radius: 9px;
    padding: 8px 14px; font-size: 13px;
}
QPushButton:hover { background: #3a3e56; border-color: #545a80; }
QPushButton:disabled { color: #6b6e85; background: #272938; }
QPushButton#primary {
    background: #6c5ce7; border: 1px solid #8578f0; color: white; font-weight: 600;
}
QPushButton#primary:hover { background: #7c6cf5; }
QPushButton#primary:disabled { background: #3b3660; color: #8f8ab5; border-color: #443f6b; }
QPushButton#ghost { background: transparent; border: 1px solid #3d4159; }
QPushButton#ghost:hover { background: #2a2d3d; }
QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background: #1b1c24; border: 1px solid #3a3d52; border-radius: 8px;
    padding: 6px 9px; selection-background-color: #6c5ce7;
}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QComboBox:focus {
    border-color: #7c6cf5;
}
QComboBox QAbstractItemView { background: #242633; selection-background-color: #6c5ce7; }
QScrollArea { border: none; }
QScrollBar:vertical { background: transparent; width: 8px; margin: 2px; }
QScrollBar::handle:vertical { background: #3d4159; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
QProgressBar { background: #1b1c24; border: none; border-radius: 4px; height: 8px; text-align: center; }
QProgressBar::chunk { background: #6c5ce7; border-radius: 4px; }
"""


def load_fonts():
    """把系统里的微软雅黑注册进 Qt（离屏/不同入口下保证中文字体可用，幂等）。"""
    from pathlib import Path

    from PyQt6.QtGui import QFontDatabase
    for f in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc",
              "C:/Windows/Fonts/simhei.ttf"):
        if Path(f).exists():
            QFontDatabase.addApplicationFont(f)


def pil_to_pix(im: Image.Image) -> QPixmap:
    """PIL(RGBA/RGB) → QPixmap（深拷贝，安全跨线程使用）。"""
    im = im.convert("RGBA")
    qim = QImage(im.tobytes("raw", "RGBA"), im.width, im.height,
                 QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(qim.copy())


def rounded_pix(pm: QPixmap, size: QSize, radius: int = 12, bg: str | None = None) -> QPixmap:
    """把图片按 KeepAspectRatio 缩放后画进带圆角底的固定尺寸画布。"""
    out = QPixmap(size)
    out.fill(Qt.GlobalColor.transparent)
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    path = QPainterPath()
    path.addRoundedRect(0, 0, size.width(), size.height(), radius, radius)
    p.setClipPath(path)
    p.fillRect(out.rect(), QColor(bg) if bg else Qt.GlobalColor.transparent)
    if not pm.isNull():
        sc = pm.scaled(size, Qt.AspectRatioMode.KeepAspectRatio,
                       Qt.TransformationMode.SmoothTransformation)
        p.drawPixmap((size.width() - sc.width()) // 2,
                     (size.height() - sc.height()) // 2, sc)
    p.end()
    return out


class FnWorker(QThread):
    """在后台线程跑 func，日志/结果/异常回主线程。"""
    log = pyqtSignal(str)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, func, *args, parent=None, **kwargs):
        super().__init__(parent)
        self._func, self._args, self._kwargs = func, args, kwargs
        self._busy = True

    def run(self):
        try:
            res = self._func(*self._args, **self._kwargs)
            self._busy = False
            self.done.emit(res)
        except Exception as e:  # noqa: BLE001
            self._busy = False
            msg = str(e) or e.__class__.__name__
            if not msg or len(msg) > 300:
                msg = f"{e.__class__.__name__}: {str(e)[:200]}"
            traceback.print_exc()
            self.failed.emit(msg)