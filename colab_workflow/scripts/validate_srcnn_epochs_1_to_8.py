"""학습 없이 저장된 1–8 epoch를 선택용20장에서 같은 조건으로 비교한다."""

from pathlib import Path
import hashlib
import json
import math
import zipfile
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

class SRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 9)
        self.conv2 = nn.Conv2d(64, 32, 1)
        self.conv3 = nn.Conv2d(32, 1, 5)

    def forward(self, x, padded=False):
        x = F.relu(self.conv1(F.pad(x, (4,4,4,4)) if padded else x))
        x = F.relu(self.conv2(x))
        return self.conv3(F.pad(x, (2,2,2,2)) if padded else x)

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
if not torch.cuda.is_available():
    raise RuntimeError("GPU 연결이 필요합니다.")
ids = [f"{i:04d}" for i in range(781, 801)]
candidates = []
for epoch in range(1, 9):
    path = ROOT / f"checkpoints/full/srcnn_full_epoch_{epoch:04d}.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["full_epoch"] != epoch or state["cursor"] != 780 or set(ids) & set(state["training_ids"]):
        raise RuntimeError(f"epoch {epoch}: 완료 상태 또는 데이터 분할 오류")
    candidates.append({"epoch": epoch, "checkpoint": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "state": state["model_state_dict"], "images": []})
model = SRCNN().cuda().float().eval()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def read_y(archive, member):
    with archive.open(member) as stream, Image.open(stream) as image:
        rgb = np.array(image.convert("RGB"), dtype=np.float32)/255
    rgb = torch.from_numpy(rgb).permute(2,0,1).unsqueeze(0)
    return (16+65.481*rgb[:,0:1]+128.553*rgb[:,1:2]+24.966*rgb[:,2:3])/255

def score(value, target):
    if value.shape[-2:] != (target.shape[-2]+12, target.shape[-1]+12) or not torch.isfinite(value).all().item():
        raise RuntimeError("출력 크기 또는 유한값 오류")
    error = value.clamp(16/255,235/255)[...,6:-6,6:-6].double()-target
    sse = error.square().sum().item()
    return {"sse": sse, "psnr_db": -10*math.log10(sse/target.numel()) if sse>0 else float("inf")}

baseline = []
with zipfile.ZipFile(ROOT/"data/archives/DIV2K_train_LR_bicubic_X4.zip") as zlr, zipfile.ZipFile(ROOT/"data/archives/DIV2K_train_HR.zip") as zhr:
    for index, image_id in enumerate(ids,1):
        lr = read_y(zlr,f"DIV2K_train_LR_bicubic/X4/{image_id}x4.png")
        hr = read_y(zhr,f"DIV2K_train_HR/{image_id}.png")
        assert hr.shape[-2:] == (lr.shape[-2]*4,lr.shape[-1]*4)
        up = F.interpolate(lr,size=hr.shape[-2:],mode="bicubic",align_corners=False,antialias=False)
        target = hr[...,6:-6,6:-6].double()
        baseline.append({"image_id": image_id, "valid_pixels": target.numel(), **score(up,target)})
        gpu_input = up.cuda()
        for item in candidates:
            model.load_state_dict(item["state"],strict=True)
            with torch.inference_mode(), torch.autocast(device_type="cuda",enabled=False):
                prediction = model(gpu_input,padded=True).cpu()
            item["images"].append({"image_id": image_id, **score(prediction,target)})
        del gpu_input,prediction
        print(f"Validation: {index}/20 {image_id} (8 checkpoints)",flush=True)

mean_base = math.fsum(r["psnr_db"] for r in baseline)/20
print(f"Mean bicubic PSNR: {mean_base:.6f} dB")
for item in candidates:
    item.pop("state")
    item["mean_psnr_db"] = math.fsum(r["psnr_db"] for r in item["images"])/20
    print(f"Epoch {item['epoch']}: mean PSNR={item['mean_psnr_db']:.6f}, gain vs bicubic={item['mean_psnr_db']-mean_base:+.6f} dB")
best = max(candidates,key=lambda item:item["mean_psnr_db"])
epoch2 = candidates[1]["mean_psnr_db"]
path = ROOT/"outputs/full/validation_epochs_1_to_8.json"
path.parent.mkdir(parents=True,exist_ok=True)
path.write_text(json.dumps({"selection_ids":ids,"border_hr":6,"data_range":1,
    "inference_dtype":"float32","sse_dtype":"float64","pytorch_version":str(torch.__version__),
    "baseline":baseline,"candidates":candidates,"best_epoch":best["epoch"],
    "tie_break":"earlier_epoch","best_gain_vs_epoch2_db":best["mean_psnr_db"]-epoch2},indent=2),encoding="utf-8")
print(f"Best epoch: {best['epoch']}")
print(f"Best minus epoch 2: {best['mean_psnr_db']-epoch2:+.6f} dB")
print(f"Saved: {path}")
del model
