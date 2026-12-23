"""全局路径与参数。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
DATA = ROOT / "data"

BASE_CKPT = MODELS / "lora" / "chibi_pxol.safetensors"   # chibi 专用 SD1.5 底模
CHIBI_LORA = MODELS / "lora" / "chibi_noneiq.safetensors"  # 备用：叠加在通用底模上
IP_ADAPTER_DIR = MODELS / "ip-adapter"
IP_ADAPTER_WEIGHT = "ip-adapter_sd15.safetensors"
IP_ENCODER_SUBFOLDER = "image_encoder"
MATTING_MODEL = MODELS / "isnet-anime.onnx"

CANVAS = (768, 1024)   # 角色归一化画布
GEN_SIZE = (576, 768)  # SD 出图尺寸（SD1.5 友好档位）
