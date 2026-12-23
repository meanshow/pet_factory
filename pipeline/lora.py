"""极简 LoRA：把 UNet 的注意力投影层包一层低秩旁路，训练/推理共用同一套命名。

不依赖 peft，不碰 transformers 版本红线；权重存成 {层名: {lora_a, lora_b}}。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

TARGETS = ("to_q", "to_k", "to_v", "to_out.0")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_a = nn.Parameter(torch.zeros(rank, base.in_features, device=dev, dtype=dt))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)

    def forward(self, x):
        return self.base(x) + (x @ self.lora_a.T @ self.lora_b.T) * self.scale


def apply_lora(unet: nn.Module, rank: int = 16, alpha: float = 16.0) -> int:
    """就地替换目标层，返回替换数量。已替换过则不重复包。"""
    n = 0
    for name, mod in list(unet.named_modules()):
        if not name.endswith(TARGETS) or not isinstance(mod, nn.Linear):
            continue
        if isinstance(getattr(mod, "base", None), nn.Linear):
            continue
        parent = unet.get_submodule(name.rsplit(".", 1)[0])
        setattr(parent, name.rsplit(".", 1)[1], LoRALinear(mod, rank, alpha))
        n += 1
    return n


def lora_state(unet: nn.Module) -> dict[str, torch.Tensor]:
    sd = {}
    for name, mod in unet.named_modules():
        if isinstance(mod, LoRALinear):
            sd[f"{name}.lora_a"] = mod.lora_a.detach().float().cpu()
            sd[f"{name}.lora_b"] = mod.lora_b.detach().float().cpu()
    return sd


def load_lora(unet: nn.Module, path: str) -> int:
    from safetensors.torch import load_file

    sd = load_file(path)
    loaded = 0
    for name, mod in unet.named_modules():
        if not isinstance(mod, LoRALinear):
            continue
        ka, kb = f"{name}.lora_a", f"{name}.lora_b"
        if ka in sd and kb in sd:
            mod.lora_a.data.copy_(sd[ka].to(mod.lora_a.dtype))
            mod.lora_b.data.copy_(sd[kb].to(mod.lora_b.dtype))
            loaded += 1
    return loaded
