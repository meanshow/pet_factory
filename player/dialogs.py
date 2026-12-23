"""设置与特征档案对话框。"""
from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFormLayout,
                             QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
                             QSpinBox, QTextEdit, QVBoxLayout)

from pipeline import llm
from player.ui_common import FnWorker


class SettingsDialog(QDialog):
    """大模型 API 设置：OpenAI 兼容（Base URL / Key / 模型）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("大模型 API 设置")
        self.setMinimumWidth(540)
        self._worker: FnWorker | None = None
        s = llm.load_settings()

        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 18)
        lay.setSpacing(12)

        head = QLabel("接入任意 OpenAI 兼容的大模型服务")
        head.setObjectName("h2")
        lay.addWidget(head)
        tip = QLabel("对话需要：Base URL、API Key、对话模型；想让桌宠“看图说话”提取形象特征，"
                     "再把「视觉模型」填上（留空则复用对话模型）。")
        tip.setObjectName("muted")
        tip.setWordWrap(True)
        lay.addWidget(tip)

        form = QFormLayout()
        form.setSpacing(10)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self.preset = QComboBox()
        self.preset.addItem("— 选择服务商预设（自动填地址和模型） —", None)
        for name, url, model, vision in llm.PRESETS:
            self.preset.addItem(name, (url, model, vision))
        self.preset.currentIndexChanged.connect(self._apply_preset)
        form.addRow("服务商", self.preset)

        self.base_url = QLineEdit(s.base_url)
        self.base_url.setPlaceholderText("https://api.openai.com/v1")
        form.addRow("Base URL", self.base_url)

        self.api_key = QLineEdit(s.api_key)
        self.api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key.setPlaceholderText("sk-…（本地 Ollama 可留空）")
        show = QCheckBox("显示")
        show.toggled.connect(lambda on: self.api_key.setEchoMode(
            QLineEdit.EchoMode.Normal if on else QLineEdit.EchoMode.Password))
        key_row = QHBoxLayout()
        key_row.addWidget(self.api_key, 1)
        key_row.addWidget(show)
        form.addRow("API Key", key_row)

        self.model = QLineEdit(s.model)
        self.model.setPlaceholderText("deepseek-flash / gpt-4o-mini / qwen-plus …")
        form.addRow("对话模型", self.model)

        self.vision_model = QLineEdit(s.vision_model)
        self.vision_model.setPlaceholderText("留空 = 复用对话模型；例：gpt-4o-mini / qwen-vl-plus")
        form.addRow("视觉模型", self.vision_model)

        self.temp = QDoubleSpinBox()
        self.temp.setRange(0.0, 1.5)
        self.temp.setSingleStep(0.05)
        self.temp.setValue(float(s.temperature))
        form.addRow("温度", self.temp)

        self.max_tokens = QSpinBox()
        self.max_tokens.setRange(40, 2000)
        self.max_tokens.setSingleStep(20)
        self.max_tokens.setValue(int(s.max_tokens))
        form.addRow("回复长度上限", self.max_tokens)

        self.thinking_chk = QCheckBox("开启深度思考（DeepSeek V4.1 Flash 等 thinking 模型默认会思考；关闭回复更快，桌宠聊天建议关闭）")
        self.thinking_chk.setChecked(bool(s.deepseek_thinking))
        form.addRow("思考模式", self.thinking_chk)

        # ---- 图像生成 API（工坊「大模型 API」出图方式用）----
        img_head = QLabel("图像生成 API（可选：让工坊用大模型做 Q 版化、10 帧挥手与闭眼图）")
        img_head.setObjectName("title")
        lay.addLayout(form)

        form2 = QFormLayout()
        form2.setSpacing(10)
        form2.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self.img_preset = QComboBox()
        self.img_preset.addItem("— 选择图像服务商预设（自动填地址、模型和协议） —", None)
        for name, url, model, proto in llm.IMAGE_PRESETS:
            self.img_preset.addItem(name, (url, model, proto))
        self.img_preset.currentIndexChanged.connect(self._apply_img_preset)
        form2.addRow("图像预设", self.img_preset)

        self.image_base_url = QLineEdit(s.image_base_url)
        self.image_base_url.setPlaceholderText("留空 = 复用上面的 Base URL（如火山方舟 https://ark.cn-beijing.volces.com/api/v3）")
        form2.addRow("图像 Base URL", self.image_base_url)

        self.image_api_key = QLineEdit(s.image_api_key)
        self.image_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.image_api_key.setPlaceholderText("留空 = 复用上面的 API Key")
        img_show = QCheckBox("显示")
        img_show.toggled.connect(lambda on: self.image_api_key.setEchoMode(
            QLineEdit.EchoMode.Normal if on else QLineEdit.EchoMode.Password))
        ikey_row = QHBoxLayout()
        ikey_row.addWidget(self.image_api_key, 1)
        ikey_row.addWidget(img_show)
        form2.addRow("图像 API Key", ikey_row)

        self.image_model = QLineEdit(s.image_model)
        self.image_model.setPlaceholderText("doubao-seedream-5-5-261028 / gpt-image-1 …")
        form2.addRow("图像模型", self.image_model)

        self.image_protocol = QComboBox()
        self.image_protocol.addItem("方舟 Seedream（JSON，/images/generations）", "ark")
        self.image_protocol.addItem("OpenAI 图像编辑（multipart，/images/edits）", "openai")
        idx = self.image_protocol.findData(s.image_protocol or "ark")
        self.image_protocol.setCurrentIndex(max(idx, 0))
        form2.addRow("图像接口协议", self.image_protocol)

        self.image_size = QLineEdit(s.image_size or "1024x1024")
        self.image_size.setPlaceholderText("1024x1024")
        form2.addRow("图像尺寸", self.image_size)

        lay.addWidget(img_head)
        lay.addLayout(form2)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setObjectName("muted")
        lay.addWidget(self.status)

        btns = QHBoxLayout()
        self.test_btn = QPushButton("测试连接")
        self.test_btn.clicked.connect(self._test)
        btns.addWidget(self.test_btn)
        btns.addStretch(1)
        cancel = QPushButton("取消")
        cancel.setObjectName("ghost")
        cancel.clicked.connect(self.reject)
        btns.addWidget(cancel)
        save = QPushButton("保存")
        save.setObjectName("primary")
        save.clicked.connect(self._save)
        btns.addWidget(save)
        lay.addLayout(btns)

    def settings(self) -> llm.Settings:
        return llm.Settings(
            base_url=self.base_url.text().strip(),
            api_key=self.api_key.text().strip(),
            model=self.model.text().strip(),
            vision_model=self.vision_model.text().strip(),
            temperature=float(self.temp.value()),
            max_tokens=int(self.max_tokens.value()),
            deepseek_thinking=self.thinking_chk.isChecked(),
            image_base_url=self.image_base_url.text().strip(),
            image_api_key=self.image_api_key.text().strip(),
            image_model=self.image_model.text().strip(),
            image_protocol=self.image_protocol.currentData() or "ark",
            image_size=self.image_size.text().strip() or "1024x1024",
        )

    def _apply_img_preset(self, idx: int):
        data = self.img_preset.itemData(idx)
        if not data:
            return
        url, model, proto = data
        self.image_base_url.setText(url)
        self.image_model.setText(model)
        j = self.image_protocol.findData(proto)
        if j >= 0:
            self.image_protocol.setCurrentIndex(j)

    def _apply_preset(self, idx: int):
        data = self.preset.itemData(idx)
        if not data:
            return
        url, model, vision = data
        self.base_url.setText(url)
        self.model.setText(model)
        self.vision_model.setText(vision)

    def _test(self):
        if self._worker is not None and self._worker.isRunning():
            return
        s = self.settings()
        if not s.ready:
            self.status.setText("请先填写 Base URL 和对话模型")
            return
        self.test_btn.setEnabled(False)
        self.status.setText("正在测试连接…")
        self._worker = FnWorker(llm.test_connection, s, parent=self)

        def ok(reply):
            self.test_btn.setEnabled(True)
            self.status.setText(f"连接成功，模型回复：{reply}")
            self.status.setStyleSheet("color:#5ad1a0;")

        def bad(msg):
            self.test_btn.setEnabled(True)
            self.status.setText(f"失败：{msg}")
            self.status.setStyleSheet("color:#ff7b7b;")

        self._worker.done.connect(ok)
        self._worker.failed.connect(bad)
        self._worker.start()

    def _save(self):
        s = self.settings()
        if not (s.ready or s.image_ready):
            QMessageBox.information(self, "提示", "至少填写对话用的 Base URL 和对话模型，或填写图像模型，才能保存。")
            return
        llm.save_settings(s)
        self.accept()


class ProfileDialog(QDialog):
    """编辑角色形象特征档案（桌宠回答外形问题的依据）。"""

    def __init__(self, pet_dir, parent=None):
        super().__init__(parent)
        self.pet_dir = pet_dir
        self.profile = llm.ensure_profile(pet_dir)
        self.setWindowTitle("角色形象特征档案")
        self.setMinimumSize(520, 470)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 18)
        lay.setSpacing(10)

        head = QLabel("这些特征决定桌宠怎样描述自己的外形")
        head.setObjectName("h2")
        lay.addWidget(head)
        src = ("来源：视觉大模型 " + (self.profile.get("model") or "")) if self.profile.get("from_vision") \
            else "来源：本地色卡估算（可手动补充瞳色、服饰等细节）"
        self.src_label = QLabel(src)
        self.src_label.setObjectName("muted")
        lay.addWidget(self.src_label)

        self.edits: dict[str, QTextEdit] = {}
        fields = [("name", "称呼", False), ("appearance", "外形特征（发色/瞳色/服饰/配饰）", True),
                  ("personality", "性格气质", True), ("speech_style", "说话风格", True),
                  ("catchphrase", "口头禅", False)]
        for key, label, multi in fields:
            lab = QLabel(label)
            lab.setObjectName("title")
            lay.addWidget(lab)
            ed = QTextEdit()
            ed.setPlainText(self.profile.get(key, ""))
            ed.setFixedHeight(74 if multi else 40)
            self.edits[key] = ed
            lay.addWidget(ed)

        btns = QHBoxLayout()
        btns.addStretch(1)
        cancel = QPushButton("取消")
        cancel.setObjectName("ghost")
        cancel.clicked.connect(self.reject)
        btns.addWidget(cancel)
        save = QPushButton("保存档案")
        save.setObjectName("primary")
        save.clicked.connect(self._save)
        btns.addWidget(save)
        lay.addLayout(btns)

    def _save(self):
        for k, ed in self.edits.items():
            self.profile[k] = ed.toPlainText().strip()
        llm.save_profile(self.pet_dir, self.profile)
        self.accept()