"""0781–0800 이미지 평균 Y-PSNR으로 단기 학습 체크포인트를 선택한다."""

from pathlib import Path
import hashlib
import json
import math
import shutil
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

if "SRCNN" not in globals():
    raise RuntimeError("SRCNN 클래스 정의 셀을 먼저 실행하세요.")
if not torch.cuda.is_available():
    raise RuntimeError("GPU 연결을 확인하세요.")
ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
split = json.loads((ROOT / "data/srcnn_subset_split.json").read_text())
LOCAL = Path(split["local_data_root"])
ids = split["checkpoint_selection_ids"]
paths = [ROOT / "checkpoints/subset_10/srcnn_last.pt"] + [
    ROOT / f"checkpoints/subset_10/extended/srcnn_epoch_{epoch:04d}.pt"
    for epoch in range(20, 111, 10)
]
checkpoints = []
for path in paths:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if set(ckpt["training_ids"]) != set(split["train_ids"]) or set(ids) & set(ckpt["training_ids"]):
        raise RuntimeError(f"학습·검증 분할이 맞지 않습니다: {path}")
    checkpoints.append({"path": str(path), "epoch": ckpt["epochs"],
                        "state": ckpt["model_state_dict"], "images": []})
checkpoints.sort(key=lambda item: item["epoch"])
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model = SRCNN().float().cuda().eval()

def read_y(path):
    with Image.open(path) as image:
        rgb = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
    rgb = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
    return (16 + 65.481 * rgb[:, 0:1] + 128.553 * rgb[:, 1:2] + 24.966 * rgb[:, 2:3]) / 255.0

def score(prediction, target):
    if prediction.shape != (1, 1, target.shape[-2] + 12, target.shape[-1] + 12):
        raise RuntimeError("예측 크기가 맞지 않습니다.")
    if not torch.isfinite(prediction).all().item():
        raise RuntimeError("예측에 유한하지 않은 값이 있습니다.")
    value = prediction.clamp(16 / 255, 235 / 255)[..., 6:-6, 6:-6].double()
    sse = (value - target).square().sum().item()
    psnr = -10 * math.log10(sse / target.numel()) if sse > 0 else float("inf")
    return sse, psnr

baseline = []
for index, image_id in enumerate(ids, 1):
    lr = read_y(LOCAL / f"DIV2K_train_LR_bicubic/X4/{image_id}x4.png")
    hr = read_y(LOCAL / f"DIV2K_train_HR/{image_id}.png")
    if hr.shape[-2:] != (lr.shape[-2] * 4, lr.shape[-1] * 4):
        raise RuntimeError(f"{image_id}: ×4 크기 불일치")
    up = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False, antialias=False)
    target = hr[..., 6:-6, 6:-6].double()
    sse, psnr = score(up, target)
    baseline.append({"image_id": image_id, "sse": sse, "psnr_db": psnr, "valid_pixels": target.numel()})
    gpu_input = up.cuda()
    for item in checkpoints:
        model.load_state_dict(item["state"], strict=True)
        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
            prediction = model(gpu_input, padded=True).cpu()
        sse, psnr = score(prediction, target)
        item["images"].append({"image_id": image_id, "sse": sse, "psnr_db": psnr})
    del gpu_input, prediction
    print(f"Validated image {image_id}: {index}/{len(ids)} (11 checkpoints)")

baseline_mean = math.fsum(row["psnr_db"] for row in baseline) / len(baseline)
print(f"Mean bicubic PSNR: {baseline_mean:.6f} dB")
for item in checkpoints:
    item.pop("state")
    item["mean_psnr_db"] = math.fsum(row["psnr_db"] for row in item["images"]) / len(ids)
    print(f"Epoch {item['epoch']}: mean PSNR={item['mean_psnr_db']:.6f}, delta={item['mean_psnr_db']-baseline_mean:+.6f} dB")
best = max(checkpoints, key=lambda item: item["mean_psnr_db"])
selected = ROOT / "checkpoints/subset_10/srcnn_best.pt"
shutil.copy2(best["path"], selected)
digest = hashlib.sha256(selected.read_bytes()).hexdigest()
improved = sum(row["psnr_db"] > base["psnr_db"] for row, base in zip(best["images"], baseline))
record = ROOT / "outputs/subset_10/checkpoint_selection.json"
record.parent.mkdir(parents=True, exist_ok=True)
record.write_text(json.dumps({"border_hr": 6, "data_range": 1, "sse_dtype": "float64",
    "tie_break": "earlier_epoch", "baseline": baseline, "baseline_mean_psnr_db": baseline_mean,
    "candidates": checkpoints, "selected_source": best["path"], "selected_copy": str(selected),
    "selected_sha256": digest}, indent=2), encoding="utf-8")
print(f"Best epoch: {best['epoch']}")
print(f"Best mean SRCNN minus bicubic: {best['mean_psnr_db']-baseline_mean:+.6f} dB")
print(f"Improved images: {improved}/{len(ids)}")
print(f"Selected checkpoint: {selected}")
print(f"Selection record: {record}")
del model
