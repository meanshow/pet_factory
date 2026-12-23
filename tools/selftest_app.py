"""工坊自测：mock 大模型服务 + 后端单测 + 可选 GUI 全流程（QT_QPA_PLATFORM=offscreen）。

    .venv\\Scripts\\python.exe tools\\selftest_app.py            # 后端 + mock LLM + 离屏 GUI（用缓存候选快速跑）
    .venv\\Scripts\\python.exe tools\\selftest_app.py --real   # 额外用真实图片跑一遍 SD 出图全流程
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from pipeline import llm  # noqa: E402
from pipeline.petbuild import build_from_anchor  # noqa: E402

MOCK_REPLY = "我的头发是鲜红色的双马尾，眼睛也是红色的哦～（甩了甩头发）"
MOCK_PROFILE = {
    "name": "阿能",
    "appearance": "鲜红色长双马尾与红色眼睛，白衬衫配黑色马甲与黑色领带，黑色长裤、红黑鞋子",
    "personality": "元气开朗、有点小恶魔的俏皮",
    "speech_style": "第一人称，语速轻快，爱用波浪号",
    "catchphrase": "交给我吧！",
}


class MockState:
    requests: list[dict] = []
    fail_once = False


class MockHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n).decode("utf-8"))
        MockState.requests.append({"path": self.path, "req": req,
                                   "auth": self.headers.get("Authorization", "")})
        if "/bad" in self.path:
            return self._send_json({"error": {"message": "invalid api key"}}, 401)
        if "/nothinking" in self.path and "thinking" in req:
            return self._send_json({"error": {"message": "Unknown field: thinking"}}, 400)
        msgs = req.get("messages", [])
        is_vision = any(isinstance(m.get("content"), list) and
                        any(p.get("type") == "image_url" for p in m["content"]
                            if isinstance(p, dict))
                        for m in msgs)
        if is_vision:
            text = json.dumps(MOCK_PROFILE, ensure_ascii=False)
        elif "只回复两个字" in json.dumps(msgs, ensure_ascii=False):
            text = "你好"
        else:
            text = MOCK_REPLY

        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            pieces = [text[i:i + 4] for i in range(0, len(text), 4)]
            for p in pieces:
                chunk = {"choices": [{"delta": {"content": p}}]}
                self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.01)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True
            return
        self._send_json({"choices": [{"message": {"role": "assistant", "content": text}}]})


def start_mock():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


def test_llm(base_url: str):
    s = llm.Settings(base_url=base_url, api_key="sk-test", model="mock-chat",
                     vision_model="mock-vision", max_tokens=120)
    assert llm.test_connection(s) == "你好", "test_connection"
    # 视觉提取
    prof = llm.describe_character(str(ROOT / "data/pets/exusiai_stand/frames/idle_0.png"), s,
                                  name_hint="小能")
    assert prof["from_vision"] and "红色" in prof["appearance"] and prof["name"] == "小能"
    last = MockState.requests[-1]["req"]
    assert last["model"] == "mock-vision", "vision model 应优先"
    assert MockState.requests[-1]["auth"] == "Bearer sk-test"
    # 流式对话
    msgs = llm.build_messages(prof, [], "你的头发是什么颜色？")
    assert "红色" in msgs[0]["content"] and "小能" in msgs[0]["content"]
    pieces = list(llm.chat(s, msgs))
    assert len(pieces) > 3 and "".join(pieces) == MOCK_REPLY, "流式拼装不对"
    # 401 错误提示
    try:
        list(llm.chat(llm.Settings(base_url=base_url + "/bad", api_key="x", model="m"),
                      [{"role": "user", "content": "hi"}]))
        raise AssertionError("应当报错")
    except llm.LLMError as e:
        assert "Key" in str(e) or "401" in str(e), str(e)
    # 非 DeepSeek 模型不带 thinking 字段
    assert "thinking" not in MockState.requests[0]["req"]
    # DeepSeek V4.1 Flash：预设正确；默认关闭思考，可开启；服务端不认 thinking 时 400 回退重试
    assert any(p[2] == "deepseek-flash" and p[3] == "deepseek-flash" and "deepseek" in p[1]
               for p in llm.PRESETS), llm.PRESETS
    ds = llm.Settings(base_url=base_url, api_key="sk-test", model="deepseek-flash")
    "".join(llm.chat(ds, [{"role": "user", "content": "你好"}], stream=False))
    assert MockState.requests[-1]["req"].get("thinking") == {"type": "disabled"}
    ds.deepseek_thinking = True
    "".join(llm.chat(ds, [{"role": "user", "content": "你好"}], stream=False))
    assert MockState.requests[-1]["req"].get("thinking") == {"type": "enabled"}
    ds.base_url = base_url + "/nothinking"
    "".join(llm.chat(ds, [{"role": "user", "content": "你好"}], stream=False))
    assert "thinking" not in MockState.requests[-1]["req"]
    print("[OK] LLM 模块：连接测试 / 视觉特征提取 / 流式对话 / 401 提示 / DeepSeek V4.1 Flash 思考开关")


def test_build():
    from PIL import Image
    anchor = Image.open(ROOT / "data/pets/exusiai_stand/frames/idle_0.png").convert("RGBA")
    out1 = build_from_anchor(anchor, "selftest_pet", ROOT / "data/_cache/selftest", eyes=None,
                             display_name="小能")
    m1 = json.loads((out1 / "meta.json").read_text(encoding="utf-8"))
    assert list(m1["actions"]) == ["idle", "wave", "hop", "sleep", "drag"]
    assert not m1["closed_eyes"]
    # 给两个眼睛框（按 idle_0 尺寸近似），验证闭眼 sleep 与睁眼不同
    w, h = anchor.size
    eyes = [(int(w * 0.42), int(h * 0.235), 24, 22), (int(w * 0.58), int(h * 0.235), 24, 22)]
    out2 = build_from_anchor(anchor, "selftest_eyes", ROOT / "data/_cache/selftest", eyes=eyes)
    m2 = json.loads((out2 / "meta.json").read_text(encoding="utf-8"))
    assert m2["closed_eyes"]
    import numpy as np
    a = np.asarray(Image.open(out2 / "frames/sleep_0.png").convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(out2 / "frames/idle_0.png").convert("RGB"), dtype=np.int16)
    assert np.abs(a - b).mean() > 0.5, "闭眼帧应和 idle 有差异"
    # 默认成品档案
    p = llm.ensure_profile(ROOT / "data/pets/exusiai_stand")
    assert p.get("appearance")
    print("[OK] petbuild：五动作 / 闭眼 sleep / 默认成品特征档案")


def _wait(app, cond, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_gui(base_url: str, real_image: str | None = None):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PIL import Image
    from PyQt6.QtWidgets import QApplication
    from player.chat_window import ChatWindow
    from player.workshop import Workshop

    app = QApplication.instance() or QApplication(sys.argv)
    work = ROOT / "_work"
    work.mkdir(exist_ok=True)

    # 1) 工坊主窗口渲染
    ws = Workshop()
    ws.show()
    _wait(app, lambda: True, 0.5)
    ws.grab().save(str(work / "gui_1_input.png"))

    # 2) 走「已有候选缓存」的选锚帧 → 框眼 → 生成流程（快速，不再跑 SD）
    if not real_image:
        # 用 exusiai_stand idle 当作候选图放进工作目录
        tmp = ROOT / "data/_cache/workshop/selftest"
        tmp.mkdir(parents=True, exist_ok=True)
        src = tmp / "cand_0.png"
        Image.open(ROOT / "data/pets/exusiai_stand/frames/idle_0.png").save(src)
        ws.name_edit.setText("小能")
        ws.src_path = str(src)
        ws.pet_name = "小能"
        ws.work_dir = tmp
        ws.tags = ""
        ws._on_generated([{"path": str(src), "score": {"total": 0.9, "clip": 0.8}, "seed": 1}])
        _wait(app, lambda: True, 0.3)
        ws.grab().save(str(work / "gui_2_pick.png"))
        ws.confirm_pick(skip_eyes=False)
        assert _wait(app, lambda: ws.stack.currentWidget() is ws.page_eyes and
                     ws.anchor_rgba is not None, 30), "抠图超时"
        # 给两个眼框
        w, h = ws.anchor_rgba.size
        ws.eyes_canvas.boxes = [(w * 0.36, h * 0.20, w * 0.46, h * 0.26),
                                (w * 0.54, h * 0.20, w * 0.64, h * 0.26)]
        ws.eyes_canvas.boxesChanged.emit()
        ws.eyes_canvas.update()
        _wait(app, lambda: True, 0.3)
        ws.grab().save(str(work / "gui_3_eyes.png"))
        ws.ai_pose_chk.setChecked(False)      # 快速路径不加载扩散模型，只验证程序化姿势
        ws.finish_build(use_eyes=True)
        assert _wait(app, lambda: ws.stack.currentWidget() is ws.page_done and
                     ws.pet_dir is not None, 60), "建桌宠超时"
        _wait(app, lambda: llm.load_profile(ws.pet_dir).get("from_vision"), 15)
        _wait(app, lambda: True, 0.4)
        ws.grab().save(str(work / "gui_4_done.png"))
        pet_dir = ws.pet_dir
    else:
        ws.set_image(real_image)
        ws.name_edit.setText("工坊测试")
        _wait(app, lambda: True, 0.2)
        ws.start_generate()
        assert _wait(app, lambda: ws.stack.currentWidget() is ws.page_pick, 240), "SD 出图超时"
        ws.grab().save(str(work / "gui_2_pick_real.png"))
        ws.confirm_pick(skip_eyes=False)
        assert _wait(app, lambda: ws.stack.currentWidget() is ws.page_eyes and
                     ws.anchor_rgba is not None, 30), "抠图超时"
        ws.grab().save(str(work / "gui_3_eyes_real.png"))
        _wait(app, lambda: True, 0.3)
        ws.finish_build(use_eyes=False)
        # 等 AI 姿势候选出来（第 4 页），挑默认模型候选并确认
        ok = _wait(app, lambda: ws.stack.currentWidget() is ws.page_pose and
                   ws.pose_ok_btn.isEnabled(), 240)
        if not ok:
            ws.grab().save(str(work / "gui_pose_stuck.png"))
            print("[DBG] page_pose=", ws.stack.currentWidget() is ws.page_pose,
                  "status=", ws.pose_status.text(),
                  "workers=", [w.isRunning() for w in ws._workers],
                  "ok=", ws.pose_ok_btn.isEnabled(), "sel=", ws.pose_sel, flush=True)
        assert ok, "AI 姿势候选超时"
        _wait(app, lambda: True, 0.4)
        ws.grab().save(str(work / "gui_4_pose_real.png"))
        assert ws.pose_sel.get("wave") and ws.pose_sel.get("drag"), "未默认选中模型姿势候选"
        ws.pose_ok_btn.click()
        assert _wait(app, lambda: ws.stack.currentWidget() is ws.page_done and
                     ws.pet_dir is not None, 90), "建桌宠超时"
        _wait(app, lambda: llm.load_profile(ws.pet_dir).get("from_vision"), 15)
        _wait(app, lambda: True, 0.4)
        ws.grab().save(str(work / "gui_5_done_real.png"))
        pet_dir = ws.pet_dir
        print("[OK] 真实图片全流程：SD 候选 → 挑锚帧 → 抠图 → 生成桌宠 → 视觉特征提取")

    assert (pet_dir / "frames/sleep_0.png").exists()
    assert ws.pet_window is not None, "桌宠窗口应已创建并显示"
    from tools.selfcheck import check_pet
    fails, warns = check_pet(pet_dir)
    assert fails == 0, f"资产校验失败 {fails}"

    # 3) 聊天窗口：流式对话 + 人设注入 + 持久化
    cw = ChatWindow(pet_dir)
    cw.show()
    cw.input.setText("你的头发是什么颜色？")
    cw.send()
    assert _wait(app, lambda: cw._worker is not None and not cw._worker.isRunning()
                 and cw._stream_bubble is None, 20), "流式对话超时"
    _wait(app, lambda: True, 0.3)
    hist = llm.load_history(pet_dir)
    assert hist and hist[-1]["role"] == "assistant" and "红色" in hist[-1]["content"], hist[-1:]
    sysmsg = [m for m in MockState.requests[-1]["req"]["messages"] if m["role"] == "system"][0]
    assert "外形" in sysmsg["content"] and "红色" in sysmsg["content"], "系统提示未注入特征"
    cw.grab().save(str(work / "gui_5_chat.png"))
    # 清理测试产物（只保留截图）
    ws.close()
    cw.close()
    from PyQt6.QtCore import QCoreApplication
    QCoreApplication.processEvents()
    print("[OK] GUI 离屏全流程：", pet_dir.name, "（截图在 _work/gui_*.png）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", nargs="?", const=r"C:\Users\lenovo\Downloads\1752992458778.jpeg",
                    default=None, help="用真实图片跑 SD 全流程")
    ap.add_argument("--keep-settings", action="store_true")
    a = ap.parse_args()

    before_pets = {p.name for p in (ROOT / "data/pets").iterdir()} if (ROOT / "data/pets").exists() else set()
    srv, base_url = start_mock()
    print("mock LLM:", base_url)
    # 临时写入 mock 设置，结束后恢复
    old = llm.SETTINGS_PATH.read_text(encoding="utf-8") if llm.SETTINGS_PATH.exists() else None
    try:
        llm.save_settings(llm.Settings(base_url=base_url, api_key="sk-test",
                                       model="mock-chat", vision_model="mock-vision"))
        test_llm(base_url)
        test_build()
        test_gui(base_url, a.real)
        print("\n全部自测通过 ✓")
    finally:
        if not a.keep_settings:
            if old is None:
                llm.SETTINGS_PATH.unlink(missing_ok=True)
            else:
                llm.SETTINGS_PATH.write_text(old, encoding="utf-8")
        srv.shutdown()
        # 清掉自测临时生成的桌宠（只删名称带自测前缀且本次新建的目录）
        pets_dir = ROOT / "data/pets"
        if pets_dir.exists():
            for d in pets_dir.iterdir():
                if d.is_dir() and d.name not in before_pets and d.name.startswith(("小能", "工坊测试")):
                    shutil.rmtree(d, ignore_errors=True)
            for cache in (ROOT / "data/_cache/workshop", ROOT / "data/_cache/selftest"):
                shutil.rmtree(cache, ignore_errors=True)


if __name__ == "__main__":
    main()