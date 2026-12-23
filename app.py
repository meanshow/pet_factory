"""Q 版桌宠工坊入口：输入一张立绘 → 生成 Q 版桌宠 → 桌面显示 → 大模型对话。

    python app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)                      # ControlNet 等模型使用相对路径加载


def main():
    from PyQt6.QtGui import QFontDatabase
    from PyQt6.QtWidgets import QApplication

    from player.workshop import Workshop

    app = QApplication(sys.argv)
    app.setApplicationName("Q版桌宠工坊")
    for f in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc",
              "C:/Windows/Fonts/simhei.ttf"):
        if Path(f).exists():
            QFontDatabase.addApplicationFont(f)
    w = Workshop()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()