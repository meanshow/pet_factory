"""图像大模型 API：以参考图生成 Q 版图 / 挥手连续帧 / 闭眼睡眠图。

两种协议（在 API 设置里选）：
  ark    : POST {base}/images/generations（JSON；参考图用 data URL 放进 image 字段）
           适用于火山方舟 Seedream 等兼容服务
  openai : POST {base}/images/edits（multipart 上传参考图）
           适用于 OpenAI gpt-image-1 等

对外流程：
  generate_q_candidate(image_path, work_dir, s)  → Q 版候选（1 张，cand_0.png）
  generate_actions(anchor_rgba, work_dir, s, n=10) → 10 帧挥手素材（打包时正放+倒放=20 帧）
                                                   + 1 张闭眼睡眠 + 1 张拖拽姿势（被从后拎起、四肢下垂）
"""
from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path

import requests
from PIL import Image

from pipeline import llm

# 用户实测用的指令：把人物 Q 版化 → 挥右手连续帧 → 闭眼图；这里拆成三个阶段分别调用图像 API
PROMPT_Q = (
    "将图片中的人物Q版化：二头身chibi比例，全身正面站立，双臂自然垂在身体两侧，"
    "简洁纯白背景，清晰线稿，保留原图的发色、发型、瞳色、服饰、配饰与配色。只输出一张Q版角色全身图。"
)

# 10 帧单向挥手素材（挥的是角色右手，即画面左侧的手臂；另一只手始终放在腰侧）
# 10 帧只包含「从画面左侧最远处 → 向画面右侧（头侧）最近处」的一次单向匀速过程，中途不折返；
# 打包时由 petbuild 正放 10 帧 + 倒放 10 帧 = 20 帧，形成一次完整的小幅左右挥手循环。
# 所有帧右臂都保持「屈肘抬起、手在头侧高度」的固定挥手姿势，只有前臂带手掌小步平移，没有抬手和收手。
WAVE_ARM_BASE = (
    "右臂屈肘抬起，右手举在画面左侧的头侧高度，手掌张开朝前，左手始终放在腰侧，"
    "身体和头部保持正面站立不变，右臂的抬起高度保持不变"
)
_WAVE_SWEEP_POS = (
    "最左端：向画面左侧外摆到最远处（小幅度，手不高于头顶、不低于肩膀）",
    "全程约 1/9 处：从最左端刚开始向画面右侧移动一小步",
    "全程约 2/9 处：继续向画面右侧平移",
    "全程约 3/9 处（1/3）：继续向画面右侧平移",
    "全程约 4/9 处：继续向画面右侧平移，接近中位",
    "全程约 5/9 处：越过中位，继续向画面右侧平移",
    "全程约 6/9 处（2/3）：继续向画面右侧平移",
    "全程约 7/9 处：继续向画面右侧平移，靠近头侧",
    "全程约 8/9 处：继续向画面右侧平移，很接近头侧",
    "最右端（终点）：手掌停在头侧旁边最近处，不遮挡脸部",
)
WAVE_FRAME_POSES = tuple(
    f"第{i + 1}帧，手掌位置为{pos}。" for i, pos in enumerate(_WAVE_SWEEP_POS)
)

WAVE_PROMPT_TMPL = (
    "在Q版图片的基础上生成角色挥右手的连续帧图片之一（一次从左向右挥手过程中的一帧）。以参考图中的Q版角色为准，"
    "保持角色的发型、发饰、服装、配色与画风完全不变，只改变右臂和右手的位置。"
    "右臂在所有帧里都保持屈肘抬起在头侧高度，全程不抬手也不放下手臂，只有前臂和手掌小幅度左右平移；"
    "这组 10 帧是一个从「画面左侧最远处」匀速移动到「头侧最近处」的单向过程，每帧只前进一小步，中途不回头、不折返。"
    "{pose}全身正面，简洁纯白背景，清晰线稿，二头身，只画一个角色。"
)

PROMPT_SLEEP = (
    "在Q版图片的基础上生成角色闭眼的图片：保持参考图中的Q版角色、身体姿势、服装、配色与画风完全不变，"
    "只把双眼改为完全闭合（安静睡觉的表情），嘴巴自然闭合，双臂仍垂在身体两侧，全身正面，简洁纯白背景，清晰线稿。"
)

# 拖拽姿势（单图）：像小猫被从背后拎起来，四肢无力地下垂
# 实测教训：Seedream 看到参考图站姿会沿用站姿，只在头顶加一只手；所以这里逐条写清「悬空、双脚离地、
# 双臂垂在身侧下方、双腿并拢下垂、不要画拎人的手/不要抓头顶」，并明确「修改参考图、不要沿用站姿」。
PROMPT_DRAG = (
    "修改参考图：保持参考图中Q版角色的发型、发饰、服装、配色与画风完全不变，"
    "但把姿势改为「被从背后拎起来」的悬空拖拽姿势（画面中只有角色本人，只输出一张图）。"
    "角色的后衣领（后颈处的衣服）被向上提起、后颈的衣服被拉紧，整个人离开地面悬在空中："
    "肩膀向上耸起、头微微低着、身体略微蜷缩；"
    "双臂完全放松无力，垂在身体两侧的下方（不要向两侧张开，不要举起，不要挥手）；"
    "双腿并拢、彻底放松地垂直下垂，脚尖朝下，双脚完全离开地面、不站立也不踩地；"
    "表情委屈、无奈、不情愿。"
    "不要沿用参考图的站立姿势，不要画拎着角色的手，不要抓头发或头顶，不要出现其他人物、手或道具；"
    "全身入画、角色居中，简洁纯白背景，清晰线稿，二头身，只画一个角色。"
)


class ImageAPIError(RuntimeError):
    """带中文说明的图像 API 调用错误，UI 直接展示 str(e)。"""


def _base(s: llm.Settings) -> str:
    base = (s.image_base_url or s.base_url).strip().rstrip("/")
    if not base:
        raise ImageAPIError("还没有配置图像 API 地址：点击右上角「API 设置」，填写图像 Base URL（或复用对话 Base URL）")
    return base


def _key(s: llm.Settings) -> str:
    return (s.image_api_key or s.api_key).strip()


def _model(s: llm.Settings) -> str:
    m = s.image_model.strip()
    if not m:
        raise ImageAPIError("还没有填写图像模型名：点击右上角「API 设置」")
    return m


def _url(s: llm.Settings, path: str) -> str:
    base = _base(s)
    return base if base.endswith(path) else f"{base}/{path}"


def _data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _http_error(r: requests.Response) -> ImageAPIError:
    detail = ""
    code = ""
    try:
        j = r.json()
        err = j.get("error", j)
        if isinstance(err, dict):
            detail = str(err.get("message") or err)[:200]
            code = str(err.get("code") or "")
        else:
            detail = str(err)[:200]
    except Exception:
        detail = (r.text or "")[:200]
    hint = {
        400: "请求参数有误（常见：模型名写错、size 不支持、参考图格式不对）",
        401: "API Key 无效或未填",
        403: "没有权限访问该图像模型（确认已在控制台开通）",
        404: "图像接口地址或模型名不对（模型 ID 可能已更新，请在「图像预设」里重新选择最新的，例如 doubao-seedream-5-5-261028）",
        413: "参考图太大",
        429: "请求太频繁或额度用尽，稍后再试",
        500: "服务端内部错误",
        503: "服务暂时不可用",
    }.get(r.status_code, f"HTTP {r.status_code}")
    low = detail.lower()
    if "copyright" in low or "outputimagesensitivecontentdetected" in code.lower() or "policyviolation" in code.lower():
        hint = ("生成结果被方舟内容审核拦截：输出图片疑似涉及版权 / 受保护角色形象（形象级过滤，换提示词无效）。"
                "请换一张原创或自设立绘；或把工坊「出图方式」切到本地 SD（离线出图，不经过方舟审核）；"
                "若确认误判可凭 Request ID 联系方舟工单")
    elif r.status_code == 429:
        if "usage limit" in low or "service has been paused" in low or "setlimitexceeded" in low:
            hint = ("该模型在当前账号里已到用量上限、服务被暂停（不是临时限流，重试无用）。"
                    "请到火山方舟控制台「开通管理」页调高该模型的用量上限或关闭「安心体验模式」，"
                    "或在「图像预设」里换用其他 Seedream 模型")
    msg = f"{hint}：{detail}" if detail else hint
    return ImageAPIError(f"{msg}（错误码 {code}）" if code else msg)


def _post(url: str, s: llm.Settings, timeout: float = 240.0, **kw) -> requests.Response:
    headers = kw.pop("headers", {}) or {}
    key = _key(s)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        return requests.post(url, headers=headers, timeout=(10, timeout), **kw)
    except requests.exceptions.ConnectTimeout:
        raise ImageAPIError("连接超时：检查网络，或图像 Base URL 是否写错")
    except requests.exceptions.ConnectionError:
        raise ImageAPIError("连不上图像 API 服务：检查网络 / Base URL")
    except requests.exceptions.ReadTimeout:
        raise ImageAPIError("图像生成超时（单张超过 4 分钟），稍后再试")
    except requests.exceptions.RequestException as e:
        raise ImageAPIError(f"请求失败：{e}")


def _decode_item(item) -> Image.Image:
    if isinstance(item, dict):
        for k in ("b64_json", "b64", "base64"):
            if item.get(k):
                raw = base64.b64decode(item[k])
                return Image.open(io.BytesIO(raw)).convert("RGB")
        for k in ("url", "image_url", "image"):
            v = item.get(k)
            if isinstance(v, str) and v:
                if v.startswith("data:"):
                    raw = base64.b64decode(v.split(",", 1)[1])
                    return Image.open(io.BytesIO(raw)).convert("RGB")
                if v.startswith("http"):
                    r = requests.get(v, timeout=120)
                    if r.status_code != 200:
                        raise ImageAPIError(f"下载生成图失败：HTTP {r.status_code}")
                    return Image.open(io.BytesIO(r.content)).convert("RGB")
                try:
                    return Image.open(io.BytesIO(base64.b64decode(v))).convert("RGB")
                except Exception:
                    pass
    raise ImageAPIError("图像 API 返回里没有找到图片数据")


def _extract_image(resp: dict) -> Image.Image:
    arr = resp.get("data") or resp.get("images") or resp.get("output") or []
    if isinstance(arr, dict):
        arr = [arr]
    if isinstance(arr, list):
        for item in arr:
            try:
                return _decode_item(item)
            except ImageAPIError:
                continue
    raise ImageAPIError("图像 API 返回格式无法识别（缺少 data / b64_json / url）")


def _gen_ark(s: llm.Settings, ref: Image.Image, prompt: str, size: str) -> Image.Image:
    url = _url(s, "images/generations")
    body = {
        "model": _model(s),
        "prompt": prompt,
        "image": _data_url(ref),
        "size": size,
        "response_format": "b64_json",
        "watermark": False,          # Seedream 默认在右下角加「AI 生成」水印，关掉
    }
    hdr = {"Content-Type": "application/json"}
    r = _post(url, s, headers=hdr, json=body)
    # 一部分兼容服务/旧模型不认 response_format、watermark，逐项去掉重试
    for opt in ("response_format", "watermark"):
        if r.status_code not in (400, 422) or opt not in body:
            break
        r.close()
        body.pop(opt, None)
        r = _post(url, s, headers=hdr, json=body)
    if r.status_code != 200:
        raise _http_error(r)
    try:
        data = r.json()
    except Exception:
        raise ImageAPIError("图像服务返回的不是 JSON，Base URL 可能不对")
    return _extract_image(data)


def _gen_openai(s: llm.Settings, ref: Image.Image, prompt: str, size: str) -> Image.Image:
    url = _url(s, "images/edits")
    buf = io.BytesIO()
    ref.convert("RGB").save(buf, format="PNG")
    files = {"image": ("ref.png", buf.getvalue(), "image/png")}
    data = {"model": _model(s), "prompt": prompt, "n": "1", "size": size}
    r = _post(url, s, files=files, data=data)
    if r.status_code != 200:
        raise _http_error(r)
    try:
        resp = r.json()
    except Exception:
        raise ImageAPIError("图像服务返回的不是 JSON，Base URL 可能不对")
    return _extract_image(resp)


def generate_image(s: llm.Settings, ref: Image.Image, prompt: str,
                   size: str | None = None) -> Image.Image:
    """以 ref 为参考图调用图像模型，返回生成的白底 RGB 图（单张）。"""
    sz = (size or s.image_size or "1024x1024").strip()
    proto = (s.image_protocol or "ark").strip().lower()
    if proto == "openai":
        return _gen_openai(s, ref, prompt, sz)
    return _gen_ark(s, ref, prompt, sz)


def ref_on_white(anchor_rgba: Image.Image, size: tuple[int, int] = (1024, 1024)) -> Image.Image:
    """把透明底锚帧放到纯白方形画布上，作为图像模型的参考图。"""
    im = anchor_rgba.convert("RGBA")
    bb = im.getchannel("A").getbbox()
    body = im.crop(bb) if bb else im
    w, h = size
    k = min((w - 64) / max(body.width, 1), (h - 64) / max(body.height, 1))
    bw, bh = max(1, round(body.width * k)), max(1, round(body.height * k))
    body = body.resize((bw, bh), Image.LANCZOS)
    can = Image.new("RGBA", size, (255, 255, 255, 255))
    can.alpha_composite(body, ((w - bw) // 2, h - 24 - bh))
    return can.convert("RGB")


# ---------------- 三个阶段 ----------------
def generate_q(s: llm.Settings, ref_rgb: Image.Image) -> Image.Image:
    """阶段 1：把原立绘 Q 版化（白底 RGB）。"""
    return generate_image(s, ref_rgb, PROMPT_Q)


def _save_prompts(work_dir: Path, **kw) -> None:
    """把用到的提示词落盘到 work_dir/api_prompts.json，方便排查实际发给模型的内容。"""
    p = Path(work_dir) / "api_prompts.json"
    data = {}
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data.update(kw)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _gen_wave(s: llm.Settings, ref_rgb: Image.Image, n: int = 10, progress=None) -> list[Image.Image]:
    n = max(1, int(n))
    out: list[Image.Image] = []
    for i in range(n):
        pose = WAVE_FRAME_POSES[i % len(WAVE_FRAME_POSES)]
        if progress:
            progress(f"正在调用图像模型生成挥手第 {i + 1}/{n} 帧…")
        out.append(generate_image(s, ref_rgb, WAVE_PROMPT_TMPL.format(pose=pose)))
    return out


def generate_wave_frames(s: llm.Settings, anchor_rgba: Image.Image, n: int = 10,
                         progress=None) -> list[Image.Image]:
    """阶段 2：以 Q 版锚帧为参考，逐帧生成 n 帧挥右手（默认 10 帧，白底 RGB）。"""
    return _gen_wave(s, ref_on_white(anchor_rgba), n=n, progress=progress)


def generate_sleep(s: llm.Settings, anchor_rgba: Image.Image) -> Image.Image:
    """阶段 3：以 Q 版锚帧为参考，生成闭眼睡眠图（白底 RGB）。"""
    return generate_image(s, ref_on_white(anchor_rgba), PROMPT_SLEEP)


def generate_drag(s: llm.Settings, anchor_rgba: Image.Image) -> Image.Image:
    """阶段 4：以 Q 版锚帧为参考，生成拖拽姿势单图（被从后拎起、四肢下垂，白底 RGB）。"""
    return generate_image(s, ref_on_white(anchor_rgba), PROMPT_DRAG)


# ---------------- 与工坊 / petbuild 对接的整段函数 ----------------
def generate_q_candidate(image_path: Path | str, work_dir: Path | str, s: llm.Settings,
                         progress=None, extra: str = "") -> list[dict]:
    """输入原立绘 → 调图像 API 做 Q 版化，写入 work_dir/cand_0.png 并返回候选列表。"""
    from pipeline.petgen import prepare

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    info = prepare(image_path, work_dir)
    if progress:
        if info.get("issues"):
            progress("[提示] " + "；".join(info["issues"]))
        progress(f"正在调用图像模型（{s.image_model}）将立绘 Q 版化…")
    img = generate_q(s, info["ref_white"])
    p = work_dir / "cand_0.png"
    img.convert("RGB").save(p)
    _save_prompts(work_dir, q=PROMPT_Q)
    meta = {
        "source": str(image_path),
        "tags": info.get("tags", ""),
        "issues": info.get("issues", []),
        "mode": "api",
        "extra": extra,
        "candidates": [{"path": str(p), "score": None, "seed": None}],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (work_dir / "gen_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    if progress:
        progress("Q 版图已生成（1 张）")
    return meta["candidates"]


def generate_actions(anchor_rgba: Image.Image, work_dir: Path | str, s: llm.Settings,
                     n: int = 10, progress=None) -> dict:
    """以 Q 版锚帧为参考，逐帧生成 n 帧挥手素材 + 1 张闭眼睡眠图 + 1 张拖拽姿势图，落盘到 work_dir。

    返回 {"wave": [png 路径...], "sleep": png 路径, "drag": png 路径}
    （白底 RGB，由 petbuild 抠图对齐后入包；挥手 10 帧在 petbuild 里正放+倒放成 20 帧）。
    """
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    ref = ref_on_white(anchor_rgba)
    ref.save(work_dir / "api_ref.png")
    _save_prompts(work_dir,
                  wave=[WAVE_PROMPT_TMPL.format(pose=WAVE_FRAME_POSES[i % len(WAVE_FRAME_POSES)])
                        for i in range(max(1, int(n)))],
                  sleep=PROMPT_SLEEP, drag=PROMPT_DRAG)
    waves = _gen_wave(s, ref, n=n, progress=progress)
    wpaths: list[str] = []
    for i, im in enumerate(waves):
        p = work_dir / f"api_wave_{i:02d}.png"
        im.save(p)
        wpaths.append(str(p))
    if progress:
        progress("正在调用图像模型生成闭眼睡眠图…")
    slp = generate_image(s, ref, PROMPT_SLEEP)
    sp = work_dir / "api_sleep.png"
    slp.save(sp)
    if progress:
        progress("正在调用图像模型生成拖拽姿势图（被从后拎起、四肢下垂；完整提示词见 api_prompts.json）…")
    drg = generate_image(s, ref, PROMPT_DRAG)
    dp = work_dir / "api_drag.png"
    drg.save(dp)
    if progress:
        progress(f"API 动作生成完成：挥手 {len(wpaths)} 帧 + 闭眼睡眠 1 张 + 拖拽姿势 1 张")
    return {"wave": wpaths, "sleep": str(sp), "drag": str(dp)}