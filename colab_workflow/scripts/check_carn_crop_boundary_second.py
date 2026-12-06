"""직전 CARN 경계 점검 셀의 공식 모델 정의로 0002를 추가 점검한다."""

from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image
import torch

if "Net" not in globals() or "eval_y" not in globals():
    raise RuntimeError("0001 CARN 경계 점검 셀을 먼저 실행하세요.")
if not torch.cuda.is_available():
    raise RuntimeError("GPU 연결이 필요합니다.")
ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
weights = ROOT / "external/CARN-pytorch/checkpoint/carn.pth"
digest = hashlib.sha256(weights.read_bytes()).hexdigest()
if digest != "85a9dd798c164f7fc1d2c303de3b5780dbb732097144f9560f1ccb5105f67cbc":
    raise RuntimeError("CARN 가중치가 다릅니다.")
net = Net(multi_scale=True, group=1).float()
net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
net = net.cuda().eval()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
with Image.open("/content/srcnn_data/DIV2K_train_LR_bicubic/X4/0002x4.png") as image:
    array = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
lr = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
h, w = lr.shape[-2:]
SIZE = 128
if min(h, w) <= SIZE:
    raise RuntimeError("크롭보다 큰 점검 이미지가 필요합니다.")
y, x = (h-SIZE)//2, (w-SIZE)//2
with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
    full = net(lr.cuda(), 4).cpu()
    cropped = net(lr[..., y:y+SIZE, x:x+SIZE].contiguous().cuda(), 4).cpu()
if full.shape != (1, 3, h*4, w*4) or cropped.shape != (1, 3, SIZE*4, SIZE*4):
    raise RuntimeError("출력 크기가 맞지 않습니다.")
if not torch.isfinite(full).all().item() or not torch.isfinite(cropped).all().item():
    raise RuntimeError("출력에 유한하지 않은 값이 있습니다.")
reference = full[..., y*4:(y+SIZE)*4, x*4:(x+SIZE)*4]
rgb_diff = (reference.double() - cropped.double()).abs()
y_diff = eval_y(reference).double() - eval_y(cropped).double()
print("Diagnostic image ID: 0002 (outside development set)")
print(f"LR crop box (y0, x0, y1, x1): {(y,x,y+SIZE,x+SIZE)}")
rows = []
for margin in (0, 4, 8, 16, 32, 64, 96, 128):
    end = SIZE*4-margin
    rgb_part = rgb_diff[..., margin:end, margin:end]
    y_part = y_diff[..., margin:end, margin:end]
    row = {"excluded_hr_margin": margin, "raw_rgb_max_abs": rgb_part.max().item(),
        "eval_y_max_abs": y_part.abs().max().item(), "eval_y_rmse": y_part.square().mean().sqrt().item()}
    rows.append(row)
    print(f"HR margin {margin:3d}: RGB max={row['raw_rgb_max_abs']:.3e}, Y max={row['eval_y_max_abs']:.3e}, Y RMSE={row['eval_y_rmse']:.3e}")
path = ROOT / "outputs/diagnostics/0002_carn_crop_boundary.json"
path.write_text(json.dumps({"image_id": "0002", "checkpoint_sha256": digest,
    "inference_dtype": "float32", "scale": 4, "lr_crop_box": [y,x,y+SIZE,x+SIZE],
    "rows": rows, "primary_border_hr": 6, "sensitivity_margin_not_yet_fixed": True}, indent=2), encoding="utf-8")
print(f"Saved: {path}")
del net
