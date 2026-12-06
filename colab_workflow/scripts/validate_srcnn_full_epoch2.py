"""본학습 2 epoch 모델을 검증 20장에서 평가하고 1 epoch 모델과 비교한다."""

from pathlib import Path
import json
import math
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

if "SRCNN" not in globals():
    raise RuntimeError("SRCNN 클래스 정의 셀을 먼저 실행하세요.")
if not torch.cuda.is_available():
    raise RuntimeError("GPU 연결을 확인하세요.")
ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
split = json.loads((ROOT / "data/srcnn_full_split.json").read_text())
LOCAL = Path(split["local_data_root"])
checkpoint_path = ROOT / "checkpoints/full/srcnn_full_epoch_0002.pt"
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
ids = split["checkpoint_selection_ids"]
assert not set(ids) & set(checkpoint["training_ids"]), "학습·검증 ID 중복"
model = SRCNN().float()
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model = model.cuda().eval()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def read_y(path):
    with Image.open(path) as image:
        rgb = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
    rgb = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
    return (16 + 65.481 * rgb[:, 0:1] + 128.553 * rgb[:, 1:2] + 24.966 * rgb[:, 2:3]) / 255.0

rows = []
for image_id in ids:
    lr = read_y(LOCAL / f"DIV2K_train_LR_bicubic/X4/{image_id}x4.png")
    hr = read_y(LOCAL / f"DIV2K_train_HR/{image_id}.png")
    if hr.shape[-2:] != (lr.shape[-2] * 4, lr.shape[-1] * 4):
        raise RuntimeError(f"{image_id}: ×4 크기 불일치")
    up = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False, antialias=False)
    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
        prediction = model(up.cuda(), padded=True).cpu()
    if prediction.shape != hr.shape or not torch.isfinite(prediction).all().item():
        raise RuntimeError(f"{image_id}: 출력 크기 또는 유한값 검사 실패")
    target = hr[..., 6:-6, 6:-6].double()
    row = {"image_id": image_id, "valid_pixels": target.numel()}
    for name, value in (("bicubic", up), ("srcnn", prediction)):
        value = value.clamp(16 / 255, 235 / 255)[..., 6:-6, 6:-6].double()
        sse = (value - target).square().sum().item()
        mse = sse / target.numel()
        row[f"{name}_sse"] = sse
        row[f"{name}_psnr"] = -10 * math.log10(mse) if mse > 0 else float("inf")
    row["delta_db"] = row["srcnn_psnr"] - row["bicubic_psnr"]
    rows.append(row)
    print(f"{image_id}: bicubic={row['bicubic_psnr']:.6f}, SRCNN={row['srcnn_psnr']:.6f}, delta={row['delta_db']:+.6f} dB")
means = {name: math.fsum(row[f"{name}_psnr"] for row in rows) / len(rows) for name in ("bicubic", "srcnn")}
print(f"Mean bicubic PSNR: {means['bicubic']:.6f} dB")
print(f"Mean SRCNN PSNR: {means['srcnn']:.6f} dB")
print(f"Mean SRCNN minus bicubic: {means['srcnn']-means['bicubic']:+.6f} dB")
previous_record = json.loads((ROOT / "outputs/full/epoch_0001_validation.json").read_text())
previous = previous_record["mean_psnr"]["srcnn"]
if [row["image_id"] for row in previous_record["images"]] != ids:
    raise RuntimeError("이전 검증과 이미지 ID가 다릅니다.")
print(f"Previous epoch 1 SRCNN PSNR: {previous:.6f} dB")
print(f"Epoch 2 minus epoch 1: {means['srcnn']-previous:+.6f} dB")
print(f"Improved images: {sum(row['delta_db'] > 0 for row in rows)}/{len(rows)}")
path = ROOT / "outputs/full/epoch_0002_validation.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps({"checkpoint": str(checkpoint_path), "border_hr": 6,
    "data_range": 1, "sse_dtype": "float64", "mean_psnr": means, "images": rows,
    "previous_epoch_mean_psnr": previous, "delta_vs_previous": means["srcnn"]-previous}, indent=2), encoding="utf-8")
print(f"Saved: {path}")
del model
