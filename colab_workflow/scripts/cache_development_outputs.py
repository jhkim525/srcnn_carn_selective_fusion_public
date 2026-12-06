"""고정된 두 모델의 개발 40장 Y 출력을 이미지별로 저장하고 재사용한다."""

from pathlib import Path
import hashlib
import json
import subprocess
import sys
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
if "SRCNN" not in globals() or not torch.cuda.is_available():
    raise RuntimeError("SRCNN 정의와 GPU 연결이 필요합니다.")
split = json.loads((ROOT / "data/development_split.json").read_text())
ids = [f"{i:04d}" for i in range(801, 841)]
if split["image_ids"] != ids:
    raise RuntimeError("개발 이미지 ID가 계획서와 다릅니다.")
LOCAL = Path(split["local_data_root"])
REPO = ROOT / "external/CARN-pytorch"
commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
if commit != "40d3514f81cccd680d846cd5ab07af35f2c8e0e2":
    raise RuntimeError("CARN 코드 버전이 다릅니다.")
srcnn_path = ROOT / "checkpoints/full/srcnn_best.pt"
carn_path = REPO / "checkpoint/carn.pth"
for name, path in (("srcnn", srcnn_path), ("carn", carn_path)):
    if hashlib.sha256(path.read_bytes()).hexdigest() != split[f"{name}_sha256"]:
        raise RuntimeError(f"{name}: 고정 모델 해시가 다릅니다.")
sys.path.insert(0, str(REPO / "carn"))
from model.carn import Net

provenance = {
    "srcnn_sha256": split["srcnn_sha256"], "carn_sha256": split["carn_sha256"],
    "carn_commit": commit, "pytorch_version": str(torch.__version__),
    "inference_dtype": "float32", "tf32": False, "rounding": "none",
    "scale": 4, "bicubic_align_corners": False, "bicubic_antialias": False,
    "y_conversion": "(16+65.481R+128.553G+24.966B)/255",
    "prediction_y_clip": [16/255, 235/255],
}
srcnn_dev = SRCNN().float()
srcnn_dev.load_state_dict(torch.load(srcnn_path, map_location="cpu", weights_only=True)["model_state_dict"], strict=True)
carn_dev = Net(multi_scale=True, group=1).float()
carn_dev.load_state_dict(torch.load(carn_path, map_location="cpu", weights_only=True), strict=True)
srcnn_dev, carn_dev = srcnn_dev.cuda().eval(), carn_dev.cuda().eval()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def read_rgb(path):
    with Image.open(path) as image:
        array = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)

def to_y(rgb):
    return (16 + 65.481*rgb[:, 0:1] + 128.553*rgb[:, 1:2] + 24.966*rgb[:, 2:3]) / 255

def check_cached(item, image_id, input_hashes):
    if item["image_id"] != image_id or item["provenance"] != provenance or item["input_sha256"] != input_hashes:
        raise RuntimeError(f"{image_id}: 저장 출력의 조건이 다릅니다. 덮어쓰지 않고 중단합니다.")
    shape = item["hr_y"].shape
    if shape != (1, 1, item["lr_y"].shape[-2]*4, item["lr_y"].shape[-1]*4):
        raise RuntimeError(f"{image_id}: 저장 LR·HR 크기 불일치")
    for name in ("hr_y", "srcnn_y", "carn_y", "bicubic_y"):
        value = item[name]
        if value.shape != shape or value.dtype != torch.float32 or not torch.isfinite(value).all().item():
            raise RuntimeError(f"{image_id}: {name} 저장 검사 실패")

DEST = ROOT / "outputs/development/cache"
DEST.mkdir(parents=True, exist_ok=True)
new_count, reused = 0, 0
for index, image_id in enumerate(ids, 1):
    lr_path = LOCAL / f"DIV2K_valid_LR_bicubic/X4/{image_id}x4.png"
    hr_path = LOCAL / f"DIV2K_valid_HR/{image_id}.png"
    input_hashes = {"lr": hashlib.sha256(lr_path.read_bytes()).hexdigest(),
                    "hr": hashlib.sha256(hr_path.read_bytes()).hexdigest()}
    path = DEST / f"{image_id}.pt"
    if path.is_file():
        cached = torch.load(path, map_location="cpu", weights_only=True)
        check_cached(cached, image_id, input_hashes)
        del cached
        reused += 1
        print(f"{index}/40 {image_id}: reused", flush=True)
        continue
    lr, hr = read_rgb(lr_path), read_rgb(hr_path)
    if hr.shape[-2:] != (lr.shape[-2]*4, lr.shape[-1]*4):
        raise RuntimeError(f"{image_id}: ×4 크기 불일치")
    lr_y, hr_y = to_y(lr), to_y(hr)
    up = F.interpolate(lr_y, size=hr_y.shape[-2:], mode="bicubic", align_corners=False, antialias=False)
    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
        srcnn_y = srcnn_dev(up.cuda(), padded=True).cpu()
        carn_rgb = carn_dev(lr.cuda(), 4).cpu()
    if not torch.isfinite(srcnn_y).all().item() or not torch.isfinite(carn_rgb).all().item():
        raise RuntimeError(f"{image_id}: 원시 출력에 유한하지 않은 값이 있습니다.")
    cached = {"image_id": image_id, "provenance": provenance, "input_sha256": input_hashes,
        "lr_y": lr_y, "hr_y": hr_y, "srcnn_y": srcnn_y.clamp(16/255, 235/255),
        "carn_y": to_y(carn_rgb.clamp(0, 1)).clamp(16/255, 235/255),
        "bicubic_y": up.clamp(16/255, 235/255)}
    check_cached(cached, image_id, input_hashes)
    temporary = path.with_suffix(".pt.tmp")
    torch.save(cached, temporary)
    temporary.replace(path)
    new_count += 1
    del cached, lr, hr, lr_y, hr_y, up, srcnn_y, carn_rgb
    print(f"{index}/40 {image_id}: saved", flush=True)
manifest = ROOT / "outputs/development/cache_manifest.json"
manifest.write_text(json.dumps({"image_ids": ids, "provenance": provenance,
    "cache_folder": str(DEST), "files": [f"{i}.pt" for i in ids]}, indent=2), encoding="utf-8")
print(f"Cached development images: {new_count+reused}/40")
print(f"New: {new_count}, reused: {reused}")
print(f"Cache folder: {DEST}")
print(f"Manifest: {manifest}")
del srcnn_dev, carn_dev
