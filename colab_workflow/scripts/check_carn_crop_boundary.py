"""개발 외 0001에서 CARN 전체·중앙 크롭 출력을 같은 좌표로 비교한다."""

from pathlib import Path
import hashlib
import json
import subprocess
import sys
import numpy as np
from PIL import Image
import torch

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
REPO = ROOT / "external/CARN-pytorch"
if not torch.cuda.is_available():
    raise RuntimeError("GPU 연결이 필요합니다.")
commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
if commit != "40d3514f81cccd680d846cd5ab07af35f2c8e0e2":
    raise RuntimeError("CARN 코드 버전이 다릅니다.")
weights = REPO / "checkpoint/carn.pth"
digest = hashlib.sha256(weights.read_bytes()).hexdigest()
if digest != "85a9dd798c164f7fc1d2c303de3b5780dbb732097144f9560f1ccb5105f67cbc":
    raise RuntimeError("CARN 가중치 SHA-256이 다릅니다.")
sys.path.insert(0, str(REPO / "carn"))
from model.carn import Net

net = Net(multi_scale=True, group=1).float()
net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
net = net.cuda().eval()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
with Image.open("/content/srcnn_data/DIV2K_train_LR_bicubic/X4/0001x4.png") as image:
    array = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
lr = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
h, w = lr.shape[-2:]
SIZE = 128
if min(h, w) <= SIZE:
    raise RuntimeError("중앙 크롭보다 큰 점검 이미지가 필요합니다.")
y, x = (h-SIZE)//2, (w-SIZE)//2
crop = lr[..., y:y+SIZE, x:x+SIZE].contiguous()
with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
    full = net(lr.cuda(), 4).cpu()
    cropped = net(crop.cuda(), 4).cpu()
if full.shape != (1, 3, h*4, w*4) or cropped.shape != (1, 3, SIZE*4, SIZE*4):
    raise RuntimeError("CARN 출력 크기가 맞지 않습니다.")
if not torch.isfinite(full).all().item() or not torch.isfinite(cropped).all().item():
    raise RuntimeError("CARN 출력에 유한하지 않은 값이 있습니다.")
reference = full[..., y*4:(y+SIZE)*4, x*4:(x+SIZE)*4]

def eval_y(rgb):
    rgb = rgb.clamp(0, 1)
    return ((16 + 65.481*rgb[:, 0:1] + 128.553*rgb[:, 1:2]
             + 24.966*rgb[:, 2:3]) / 255).clamp(16/255, 235/255)

rgb_diff = (reference.double() - cropped.double()).abs()
y_diff = eval_y(reference).double() - eval_y(cropped).double()
print("Diagnostic image ID: 0001 (outside development set)")
print(f"LR crop box (y0, x0, y1, x1): {(y, x, y+SIZE, x+SIZE)}")
rows = []
for margin in (0, 4, 8, 16, 32, 64, 96, 128):
    end = SIZE*4-margin
    rgb_part = rgb_diff[..., margin:end, margin:end]
    y_part = y_diff[..., margin:end, margin:end]
    row = {"excluded_hr_margin": margin, "raw_rgb_max_abs": rgb_part.max().item(),
        "eval_y_max_abs": y_part.abs().max().item(), "eval_y_rmse": y_part.square().mean().sqrt().item()}
    rows.append(row)
    print(f"HR margin {margin:3d}: RGB max={row['raw_rgb_max_abs']:.3e}, Y max={row['eval_y_max_abs']:.3e}, Y RMSE={row['eval_y_rmse']:.3e}")
path = ROOT / "outputs/diagnostics/0001_carn_crop_boundary.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps({"image_id": "0001", "commit": commit, "checkpoint_sha256": digest,
    "inference_dtype": "float32", "scale": 4, "lr_crop_box": [y,x,y+SIZE,x+SIZE],
    "rows": rows, "primary_border_hr": 6, "sensitivity_margin_not_yet_fixed": True}, indent=2), encoding="utf-8")
print(f"Saved: {path}")
del net
