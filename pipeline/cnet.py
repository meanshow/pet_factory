"""骨架控姿态出图：SD1.5 + OpenPose ControlNet + IP-Adapter（身份参考）。

骨架决定手臂/腿的位置 → 同一动作的帧只差骨架角度，服装与角色由 IP-Adapter + （可选）LoRA 锁定。
"""
from __future__ import annotations

import os
from functools import lru_cache

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from PIL import Image

from config import BASE_CKPT, IP_ADAPTER_DIR, IP_ADAPTER_WEIGHT, IP_ENCODER_SUBFOLDER

CNET_PATH = "models/controlnet/openpose/diffusion_pytorch_model.safetensors"
CNET_CFG = "models/controlnet/openpose/config.json"

NEGATIVE = ("realistic, 3d, multiple girls, character sheet, extra limbs, bad hands, "
            "text, watermark, worst quality, low quality, cropped, out of frame, "
            "deformed, distorted body, long legs, adult proportions, nsfw, "
            # 抠图友好：禁止模型自绘披风/阴影/渐变背景（曾导致 drag 帧背景抠不干净）
            "cape, cloak, coat tail, wings, shadow, drop shadow, gradient background, "
            "grey background, dark background, floor, ground, "
            # 肢体不要往脸上凑
            "praying hands, hands together, hands clasped, hand on face, hand on cheek, "
            "hand near chin, hands in front of chest, "
            # 挥手只抬一只手
            "both hands up, two hands raised")


@lru_cache(maxsize=1)
def pipe(lora: str | None = None):
    from diffusers import ControlNetModel, DPMSolverMultistepScheduler, StableDiffusionControlNetPipeline

    from config import BASE_CKPT as _CKPT, ROOT

    cnet = ControlNetModel.from_pretrained("models/controlnet/openpose", torch_dtype=torch.float16)
    p = StableDiffusionControlNetPipeline.from_single_file(
        str(_CKPT), controlnet=cnet, torch_dtype=torch.float16,
        safety_checker=None, requires_safety_checker=False,
    )
    p.scheduler = DPMSolverMultistepScheduler.from_config(p.scheduler.config, use_karras_sigmas=True)
    p.load_ip_adapter(str(IP_ADAPTER_DIR), subfolder="", weight_name=IP_ADAPTER_WEIGHT,
                      image_encoder_folder=IP_ENCODER_SUBFOLDER)
    if lora:
        from pipeline.lora import apply_lora, load_lora

        n = apply_lora(p.unet, rank=16)
        load_lora(p.unet, lora)
        print(f"      [lora] 已加载 {lora}（{n} 层）", flush=True)
    p.to("cuda")
    p.set_progress_bar_config(disable=True)
    p.enable_vae_slicing()
    return p


def pose_image(pose: str, size: tuple[int, int]) -> Image.Image:
    from pipeline.pose import draw

    return draw(pose, size)


# ---------------- 以 Q 版锚帧为基准，生成挥手 / 拖拽姿势（img2img + ControlNet + IP-Adapter） ----------------
# 为什么用 img2img 而不是纯 txt2img：实测纯 txt2img（ip 0.92~1.0）虽然会抬手，但衣服、发型甚至猫耳都会换；
# img2img 强度 0.88~0.92 + 倾斜骨架，能在抬起手/被拎起的同时保留锚帧的构图、配色和大部分服饰。
POSE_STYLE = ("chibi, full body, solo, simple white background, clean lineart, best quality")
POSE_PROMPTS = {
    "wave_up": POSE_STYLE + ", waving hello, one hand raised beside head, other arm at side, "
                           "calm smile, front view",
    "drag_lift": POSE_STYLE + ", being picked up by the collar, body dangling, tilted body, "
                             "arms hanging down limply at sides, feet off the ground, calm",
}
POSE_CONFIG = {
    # pose: (strength, seeds)
    "wave_up": (0.88, (7, 21)),
    "drag_lift": (0.90, (7, 21)),
}


@lru_cache(maxsize=1)
def img2img_pipe():
    """复用 cnet.pipe() 的组件构建 img2img 管线（不重复加载权重）。"""
    from diffusers import StableDiffusionControlNetImg2ImgPipeline

    p = StableDiffusionControlNetImg2ImgPipeline(**pipe().components)
    p.set_progress_bar_config(disable=True)
    return p


def anchor_ref(anchor: Image.Image, size: tuple[int, int] = (512, 768)) -> Image.Image:
    """把透明底锚帧放进白底 512×768 参考图（脚底留 16px、水平居中），与骨架姿势比例一致。"""
    anchor = anchor.convert("RGBA")
    bb = anchor.getchannel("A").getbbox()
    body = anchor.crop(bb) if bb else anchor
    w, h = size
    k = min((h - 52) / body.height, (w - 42) / body.width)
    bw, bh = max(1, round(body.width * k)), max(1, round(body.height * k))
    body = body.resize((bw, bh), Image.LANCZOS)
    can = Image.new("RGBA", size, (255, 255, 255, 255))
    can.alpha_composite(body, ((w - bw) // 2, h - 16 - bh))
    return can.convert("RGB")


def gen_pose(ref_rgb: Image.Image, pose: str, prompt: str | None = None,
             strength: float | None = None, ip: float = 0.95, cnet: float = 0.95,
             steps: int = 28, seed: int = 7, size: tuple[int, int] = (512, 768)) -> Image.Image:
    """以 Q 版锚帧 ref_rgb 为 init + IP 参考，按骨架 pose 重画一张姿势图（白底 RGB）。"""
    p = img2img_pipe()
    p.set_ip_adapter_scale(ip)
    if prompt is None:
        prompt = POSE_PROMPTS.get(pose, POSE_STYLE)
    if strength is None:
        strength = POSE_CONFIG.get(pose, (0.88, (7,)))[0]
    cond = pose_image(pose, size)
    g = torch.Generator("cuda").manual_seed(seed)
    img = p(prompt=prompt, negative_prompt=NEGATIVE, image=ref_rgb.resize(size),
            control_image=cond, num_inference_steps=steps, guidance_scale=6.5,
            controlnet_conditioning_scale=cnet, strength=strength,
            ip_adapter_image=ref_rgb.resize(size), generator=g).images[0]
    return img


def gen_pose_candidates(anchor: Image.Image, out_dir, progress=None,
                        seed_base: int = 0) -> dict:
    """批量出挥手 / 拖拽候选：{pose: [png 路径, ...]}。失败直接抛异常由上层降级。"""
    from pathlib import Path

    try:                                   # 评分模型先让出显存（否则 8G 卡会疯狂换页，每张 8 秒变 60 秒+）
        from pipeline import scoring
        scoring.offload()
    except Exception:
        pass
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = anchor_ref(anchor)
    ref.save(out_dir / "pose_ref.png")
    result: dict[str, list[str]] = {}
    for pose in ("wave_up", "drag_lift"):
        strength, seeds = POSE_CONFIG[pose]
        paths = []
        for i, seed in enumerate(seeds):
            if progress:
                progress(f"正在生成{'挥手' if pose == 'wave_up' else '拖拽'}姿势候选 "
                         f"{i + 1}/{len(seeds)}（约 8 秒/张）…")
            im = gen_pose(ref, pose, strength=strength, seed=seed + seed_base)
            pth = out_dir / f"pose_{pose}_{i}.png"
            im.save(pth)
            paths.append(str(pth))
        result[pose] = paths
    return result


def gen(ref: Image.Image, pose: str, extra: str = "", ip: float = 0.65, cnet: float = 0.95,
        steps: int = 26, seed: int = 20261130, size: tuple[int, int] = (512, 768),
        lora: str | None = None, poses: dict | None = None,
        negative: str | None = None) -> Image.Image:
    p = pipe(lora)
    p.set_ip_adapter_scale(ip)
    cond = pose_image(pose, size) if poses is None else poses[pose]
    g = torch.Generator("cuda").manual_seed(seed)
    img = p(prompt=extra, negative_prompt=negative or NEGATIVE, image=cond,
            num_inference_steps=steps, guidance_scale=6.5,
            controlnet_conditioning_scale=cnet, ip_adapter_image=ref, generator=g,
            width=size[0], height=size[1]).images[0]
    return img


if __name__ == "__main__":
    import sys
    from pathlib import Path

    ref = Image.open(sys.argv[1]).convert("RGB")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "data/_cache/cnet_test")
    out.mkdir(parents=True, exist_ok=True)
    for n in ["stand", "wave_up", "hop_crouch", "hop_air"]:
        im = gen(ref, n, "chibi, full body, solo, standing, simple white background, "
                          "clean lineart, best quality", seed=7)
        im.save(out / f"{n}.png")
        print("saved", n, flush=True)
