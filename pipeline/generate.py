"""Q 版化生成：Counterfeit-V2.5 (SD1.5) + IP-Adapter，多候选出图。

用法（单测）：
    python -m pipeline.generate --ref data/_cache/ref_white.png --out data/_cache/cand
"""
from __future__ import annotations

import os
from functools import lru_cache

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from PIL import Image

from config import BASE_CKPT, GEN_SIZE, IP_ADAPTER_DIR, IP_ADAPTER_WEIGHT, IP_ENCODER_SUBFOLDER

STYLE = ("chibi, full body, solo, standing, simple white background, clean lineart, "
         "best quality")

NEGATIVE = ("realistic, 3d, multiple girls, character sheet, extra limbs, bad anatomy, "
            "animal ears, cat ears, hat, armor, purple dress, text, watermark, "
            "worst quality, low quality, cropped, out of frame, nsfw")


@lru_cache(maxsize=1)
def pipe():
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    p = StableDiffusionPipeline.from_single_file(
        str(BASE_CKPT), torch_dtype=torch.float16, safety_checker=None,
        requires_safety_checker=False,
    )
    p.scheduler = DPMSolverMultistepScheduler.from_config(p.scheduler.config, use_karras_sigmas=True)
    p.load_ip_adapter(
        str(IP_ADAPTER_DIR), subfolder="", weight_name=IP_ADAPTER_WEIGHT,
        image_encoder_folder=IP_ENCODER_SUBFOLDER,
    )
    p.to("cuda")
    p.set_progress_bar_config(disable=True)
    p.enable_vae_slicing()
    return p


def build_prompt(extra: str = "", style: bool = True) -> str:
    if not extra:
        return STYLE
    return f"{STYLE}, {extra}" if style else extra


def candidates(ref: Image.Image, extra: str = "", n: int = 4, steps: int = 26,
               cfg: float = 6.5, ip_scale: float = 0.65, size: tuple[int, int] = GEN_SIZE,
               base_seed: int = 20261130, prompt_style: bool = True) -> list[Image.Image]:
    """以 ref 为身份参考，出 n 张 Q 版候选（txt2img + IP-Adapter）。"""
    p = pipe()
    p.set_ip_adapter_scale(ip_scale)
    out = []
    for i in range(n):
        g = torch.Generator("cuda").manual_seed(base_seed + i * 7919)
        img = p(
            prompt=build_prompt(extra, prompt_style), negative_prompt=NEGATIVE,
            num_inference_steps=steps, guidance_scale=cfg,
            width=size[0], height=size[1], ip_adapter_image=ref, generator=g,
        ).images[0]
        out.append(img)
    return out


def img2img(init: Image.Image, extra: str = "", strength: float = 0.55, steps: int = 26,
            cfg: float = 6.5, ip_scale: float = 0.7, seed: int = 20261130,
            size: tuple[int, int] = GEN_SIZE) -> Image.Image:
    """在已有图上做小幅改写（补眨眼帧、改姿态时用）。"""
    from diffusers import StableDiffusionImg2ImgPipeline

    p = StableDiffusionImg2ImgPipeline(**pipe().components)
    p.set_ip_adapter_scale(ip_scale)
    g = torch.Generator("cuda").manual_seed(seed)
    img = p(prompt=build_prompt(extra), negative_prompt=NEGATIVE,
            image=init.convert("RGB").resize(size), strength=strength,
            num_inference_steps=steps, guidance_scale=cfg, ip_adapter_image=init, generator=g,
            ).images[0]
    return img


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--ip", type=float, default=0.65)
    ap.add_argument("--steps", type=int, default=26)
    a = ap.parse_args()
    ref = Image.open(a.ref).convert("RGB")
    os.makedirs(a.out, exist_ok=True)
    for i, im in enumerate(candidates(ref, n=a.n, ip_scale=a.ip, steps=a.steps)):
        im.save(os.path.join(a.out, f"cand_{i}.png"))
    print("saved", a.n, "candidates to", a.out)
