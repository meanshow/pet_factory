"""图像大模型 API 通道自测：mock 图像服务 + 后端 + 离屏 GUI 全流程。

    .venv\\Scripts\\python.exe tools\\selftest_imageapi.py
"""
from __future__ import annotations

import base64
import io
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

from PIL import Image  # noqa: E402

from pipeline import imageapi, llm  # noqa: E402
from pipeline.petbuild import build_from_anchor  # noqa: E402

SIZE = 1024
M3 = ROOT / "data/pets/m3/frames"


def _on_white(path: Path, size: int = SIZE) -> Image.Image:
    im = Image.open(path).convert("RGBA")
    bb = im.getchannel("A").getbbox()
    body = im.crop(bb) if bb else im
    k = min((size - 64) / max(body.width, 1), (size - 64) / max(body.height, 1))
    body = body.resize((max(1, round(body.width * k)), max(1, round(body.height * k))), Image.LANCZOS)
    can = Image.new("RGBA", (size, size), (255, 255, 255, 255))
    can.alpha_composite(body, ((size - body.width) // 2, size - 24 - body.height))
    return can.convert("RGB")


_Q = _on_white(M3 / "idle_0.png")
_WAVES = [_on_white(M3 / f"wave_{i % 12}.png") for i in range(10)]
_SLEEP = _on_white(M3 / "sleep_0.png")
_DRAG = _on_white(M3 / "drag_0.png")


def _b64(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class State:
    posts: list[dict] = []
    reject_response_format = False


def _pick_image(prompt: str) -> Image.Image:
    if "闭眼" in prompt:
        return _SLEEP
    if "Q版化" in prompt:
        return _Q
    if "拖拽" in prompt or "拎" in prompt:
        return _DRAG
    if "挥手" in prompt:
        for i in range(10, 0, -1):
            if f"第{i}帧" in prompt:
                return _WAVES[i - 1]
        return _WAVES[0]
    return _Q


class MockImageHandler(BaseHTTPRequestHandler):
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
        raw = self.rfile.read(n)
        ctype = self.headers.get("Content-Type", "")
        rec = {"path": self.path, "auth": self.headers.get("Authorization", ""), "ctype": ctype}
        if "multipart/form-data" in ctype:
            text = raw.decode("utf-8", "ignore")
            rec.update(kind="multipart", has_image=('name="image"' in text), prompt=text)
            prompt = text
        else:
            req = json.loads(raw.decode("utf-8"))
            rec.update(kind="json", has_image=bool(req.get("image")) or bool(req.get("images")),
                       prompt=req.get("prompt", ""), model=req.get("model"), size=req.get("size"),
                       response_format=req.get("response_format"), watermark=req.get("watermark"))
            if State.reject_response_format and "response_format" in req:
                State.posts.append(rec)
                return self._send_json({"error": {"message": "response_format is not supported"}}, 400)
            prompt = req.get("prompt", "")
        State.posts.append(rec)
        if "/bad" in self.path:
            return self._send_json({"error": {"message": "invalid api key"}}, 401)
        if "/limit" in self.path:
            return self._send_json({"error": {"code": "SetLimitExceeded", "message":
                "Your account [123] has reached the set usage limit for the [doubao-seedream-5-0-flash] "
                "model, and the model service has been paused. To continue using this model, please visit the "
                "Model Activation page to adjust or close the \"Safe Experience Mode\"."}}, 429)
        if "/copyright" in self.path:
            return self._send_json({"error": {"code": "OutputImageSensitiveContentDetected.PolicyViolation",
                "message": "The request failed because the output image may be related to copyright restrictions. "
                           "Request id: 0218test"}}, 400)
        if "/images/generations" not in self.path and "/images/edits" not in self.path:
            return self._send_json({"error": {"message": "not found"}}, 404)
        # 交替返回 b64_json 与 url 两种格式，覆盖解析分支
        idx = len(State.posts)
        if idx % 3 == 0:
            return self._send_json({"data": [{"b64_json": _b64(_pick_image(prompt))}]})
        return self._send_json({"data": [{"url": "data:image/png;base64," + _b64(_pick_image(prompt))}]})


def start_mock():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockImageHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


def test_protocols(base_url: str):
    s = llm.Settings(base_url=base_url, api_key="sk-test", model="mock-chat",
                     image_model="mock-image", image_protocol="ark", image_size="1024x1024")
    assert s.ready and s.image_ready
    assert imageapi.generate_image(s, _Q, "测试").size == (SIZE, SIZE)
    last = State.posts[-1]
    assert last["kind"] == "json" and last["has_image"] and last["model"] == "mock-image"
    assert last["auth"] == "Bearer sk-test" and last["size"] == "1024x1024"
    assert last["watermark"] is False, "应关闭 Seedream 的 AI 生成水印"
    # 预设必须都是方舟当前在架的 Seedream 模型（250828 已下线会报 404）
    ids = {p[2] for p in llm.IMAGE_PRESETS if p[3] == "ark"}
    assert "doubao-seedream-4-0-250828" not in ids and "doubao-seedream-5-5-261028" in ids, ids
    assert all(x.startswith("https://ark.cn-beijing.volces.com/api/v3") for x in
               {p[1] for p in llm.IMAGE_PRESETS if p[3] == "ark"})
    # 400 时去掉 response_format 重试一次
    State.reject_response_format = True
    n0 = len(State.posts)
    assert imageapi.generate_image(s, _Q, "测试重试").size == (SIZE, SIZE)
    assert len(State.posts) - n0 == 2 and State.posts[-1].get("response_format") is None, State.posts[-2:]
    State.reject_response_format = False
    # openai 协议（multipart /images/edits）
    s2 = llm.Settings(image_base_url=base_url, image_api_key="sk-img", image_model="mock-image",
                      image_protocol="openai")
    assert not s2.ready and s2.image_ready
    assert imageapi.generate_image(s2, _Q, "将图片中的人物Q版化").size == (SIZE, SIZE)
    last = State.posts[-1]
    assert last["path"].endswith("/images/edits") and last["kind"] == "multipart" and last["has_image"]
    assert last["auth"] == "Bearer sk-img"
    # 401 中文错误
    try:
        imageapi.generate_image(llm.Settings(image_base_url=base_url + "/bad", image_model="m"), _Q, "x")
        raise AssertionError("应当报错")
    except imageapi.ImageAPIError as e:
        assert "Key" in str(e), str(e)
    # 429 额度暂停（方舟安心体验模式用量上限）应给出可操作的中文提示
    try:
        imageapi.generate_image(llm.Settings(image_base_url=base_url + "/limit", image_model="m"), _Q, "x")
        raise AssertionError("应当报错")
    except imageapi.ImageAPIError as e:
        assert "用量上限" in str(e) and "开通管理" in str(e), str(e)
    # 400 版权拦截（方舟 OutputImageSensitiveContentDetected）应给出准确提示且不误报成"参数有误"
    try:
        imageapi.generate_image(llm.Settings(image_base_url=base_url + "/copyright", image_model="m"), _Q, "x")
        raise AssertionError("应当报错")
    except imageapi.ImageAPIError as e:
        msg = str(e)
        assert "版权" in msg and "参数有误" not in msg and "OutputImageSensitiveContentDetected" in msg, msg
    print("[OK] 图像 API 协议：ark JSON(b64/url) / 400 重试 / openai multipart / 401 提示")


def test_pipeline(base_url: str):
    s = llm.Settings(image_base_url=base_url, image_api_key="sk-test", image_model="mock-image",
                     image_protocol="ark")
    work = ROOT / "data/_cache/selftest_api"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    src = work / "src.png"
    _Q.save(src)
    logs: list[str] = []
    cands = imageapi.generate_q_candidate(src, work, s, progress=logs.append)
    assert len(cands) == 1 and Path(cands[0]["path"]).name == "cand_0.png"
    assert (work / "gen_meta.json").exists() and (work / "cand_0.png").exists()
    assert any("Q 版" in x for x in logs)
    from pipeline.petgen import matte_full
    cands = imageapi.generate_q_candidate(src, work, s)
    anchor = matte_full(Image.open(cands[0]["path"]))
    assert anchor.mode == "RGBA" and anchor.getchannel("A").getbbox() is not None
    res = imageapi.generate_actions(anchor, work, s, n=10, progress=logs.append)
    assert len(res["wave"]) == 10 and Path(res["sleep"]).exists() and Path(res["drag"]).exists()
    assert all(Path(p).exists() for p in res["wave"])
    pj = json.loads((work / "api_prompts.json").read_text(encoding="utf-8"))
    assert pj["q"] == imageapi.PROMPT_Q and pj["drag"] == imageapi.PROMPT_DRAG
    assert pj["sleep"] == imageapi.PROMPT_SLEEP and len(pj["wave"]) == 10
    assert any("悬空拖拽姿势" in (x.get("prompt") or "") for x in State.posts), "拖拽提示词没有发给图像 API"
    state = State
    n_before = len(state.posts)
    out = build_from_anchor(anchor, "selftest_api", ROOT / "data/_cache/selftest",
                            wave_frames=res["wave"], sleep_src=res["sleep"],
                            drag_src=res["drag"], display_name="API测试")
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert list(meta["actions"]) == ["idle", "wave", "hop", "sleep", "drag"]
    assert meta["actions"]["wave"]["api_wave"] and meta["actions"]["wave"]["pingpong"]
    assert len(meta["actions"]["wave"]["frames"]) == 20, meta["actions"]["wave"]["frames"]
    assert meta["actions"]["sleep"]["api_sleep"] and meta["closed_eyes"]
    assert meta["actions"]["drag"]["api_drag"] and meta["actions"]["drag"]["frames"] == ["drag_0.png"]
    d0 = Image.open(out / "frames/drag_0.png")
    assert d0.mode == "RGBA" and d0.size == tuple(meta["canvas"]) and d0.getchannel("A").getextrema()[0] == 0
    for i in range(20):
        assert (out / "frames" / f"wave_{i}.png").exists()
    # 正放 10 帧 + 倒放 10 帧：wave_10 应与 wave_9 相同、wave_19 应与 wave_0 相同
    import numpy as np
    assert (out / "frames/wave_10.png").read_bytes() != b"" and np.array_equal(
        np.asarray(Image.open(out / "frames/wave_10.png")), np.asarray(Image.open(out / "frames/wave_9.png"))), "倒放边界不对"
    assert np.array_equal(
        np.asarray(Image.open(out / "frames/wave_19.png")), np.asarray(Image.open(out / "frames/wave_0.png"))), "倒放末尾不对"
    assert not np.array_equal(
        np.asarray(Image.open(out / "frames/wave_0.png")), np.asarray(Image.open(out / "frames/wave_9.png"))), "首尾应不同（单向素材）"
    assert (out / "frames" / "hop_5.png").exists() and (out / "frames" / "drag_0.png").exists()
    assert not (out / "frames" / "drag_1.png").exists() and not (out / "frames" / "drag_3.png").exists()
    # 挥手 10 帧应是抠好底的对齐帧（透明底且尺寸 = canvas）
    w0 = Image.open(out / "frames/wave_0.png")
    assert w0.mode == "RGBA" and w0.size == tuple(meta["canvas"])
    assert Image.open(out / "frames/wave_0.png").getchannel("A").getextrema()[0] == 0
    a = np.asarray(Image.open(out / "frames/sleep_0.png").convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(out / "frames/idle_0.png").convert("RGB"), dtype=np.int16)
    assert np.abs(a - b).mean() > 0.5, "API 闭眼帧应和 idle 有差异"
    from tools.selfcheck import check_pet
    fails, warns = check_pet(out)
    assert not fails, f"资产校验失败：{fails}"
    print(f"[OK] API 出图管线：Q版1张 → 10帧挥手 + 闭眼 → 对齐打包（请求 {n_before} 次，日志 {len(logs)} 条）")


def _wait(app, cond, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_gui(base_url: str):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from player.workshop import Workshop

    app = QApplication.instance() or QApplication(sys.argv)
    work = ROOT / "_work"
    work.mkdir(exist_ok=True)
    ws = Workshop()
    ws.show()
    _wait(app, lambda: True, 0.3)
    idx = ws.engine_combo.findData("api")
    ws.engine_combo.setCurrentIndex(idx)
    assert ws._is_api() and not ws.mode_combo.isEnabled()
    ws.name_edit.setText("API测试")
    ws.pet_name = "API测试"
    src = ROOT / "data/_cache/selftest_api/src.png"
    ws.set_image(str(src))
    _wait(app, lambda: True, 0.2)
    ws.grab().save(str(work / "api_1_input.png"))
    ws.start_generate()
    assert _wait(app, lambda: ws.stack.currentWidget() is ws.page_pick and len(ws.cards) == 1, 90), \
        f"API Q 版化超时：{ws.log.toPlainText()[-200:]}"
    assert ws.pick_next_btn.text().startswith("下一步：生成 API 动作") and not ws.pick_skip_btn.isVisible()
    ws.grab().save(str(work / "api_2_pick.png"))
    ws.pick_next_btn.click()
    ok = _wait(app, lambda: ws.stack.currentWidget() is ws.page_api and ws.api_ok_btn.isEnabled(), 180)
    if not ok:
        ws.grab().save(str(work / "api_3_stuck.png"))
    assert ok, f"API 动作超时：{ws.api_status.text()} | {ws.api_log.toPlainText()[-300:]}"
    assert len(ws.api_wave) == 10 and ws.api_sleep and ws.api_drag
    _wait(app, lambda: True, 0.3)
    ws.grab().save(str(work / "api_3_actions.png"))
    ws.api_ok_btn.click()
    assert _wait(app, lambda: ws.stack.currentWidget() is ws.page_done and ws.pet_dir is not None, 90), \
        "API 建桌宠超时"
    _wait(app, lambda: True, 0.4)
    ws.grab().save(str(work / "api_4_done.png"))
    pet_dir = ws.pet_dir
    meta = json.loads((pet_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["actions"]["wave"]["api_wave"] and meta["actions"]["sleep"]["api_sleep"]
    assert meta["actions"]["drag"]["api_drag"] and len(list((pet_dir / "frames").glob("drag_*.png"))) == 1
    assert len(list((pet_dir / "frames").glob("wave_*.png"))) == 20
    from tools.selfcheck import check_pet
    fails, _w = check_pet(pet_dir)
    assert not fails, f"GUI 产物校验失败：{fails}"
    ws.close()
    print("[OK] GUI 离屏 API 全流程：Q版化 → 挑图 → API 10帧挥手+闭眼 → 打包 → 桌宠（截图 _work/api_*.png）")


def main():
    before = {p.name for p in (ROOT / "data/pets").iterdir()} if (ROOT / "data/pets").exists() else set()
    old = llm.SETTINGS_PATH.read_text(encoding="utf-8") if llm.SETTINGS_PATH.exists() else None
    srv, base_url = start_mock()
    print("mock 图像服务:", base_url)
    try:
        # 仅图像 API 的配置（不配对话模型）——验证 Settings.image_ready 独立生效
        llm.save_settings(llm.Settings(image_base_url=base_url, image_api_key="sk-test",
                                       image_model="mock-image", image_protocol="ark"))
        test_protocols(base_url)
        test_pipeline(base_url)
        test_gui(base_url)
        print("\n图像 API 自测全部通过 ✓")
    finally:
        if old is None:
            llm.SETTINGS_PATH.unlink(missing_ok=True)
        else:
            llm.SETTINGS_PATH.write_text(old, encoding="utf-8")
        srv.shutdown()
        pets = ROOT / "data/pets"
        if pets.exists():
            for d in pets.iterdir():
                if d.is_dir() and d.name not in before and d.name.startswith("API测试"):
                    shutil.rmtree(d, ignore_errors=True)
        for cache in (ROOT / "data/_cache/workshop", ROOT / "data/_cache/selftest",
                      ROOT / "data/_cache/selftest_api"):
            shutil.rmtree(cache, ignore_errors=True)


if __name__ == "__main__":
    main()