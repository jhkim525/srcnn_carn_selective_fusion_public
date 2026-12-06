"""선택한 안정성 보완 SRCNN의 개발40장 출력을 별도 보관한다."""
from pathlib import Path
import hashlib
import json
import torch
import torch.nn as nn
import torch.nn.functional as F

class SRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1,64,9)
        self.conv2 = nn.Conv2d(64,32,1)
        self.conv3 = nn.Conv2d(32,1,5)

    def forward(self,x,padded=False):
        x = F.relu(self.conv1(F.pad(x,(4,4,4,4)) if padded else x))
        x = F.relu(self.conv2(x))
        return self.conv3(F.pad(x,(2,2,2,2)) if padded else x)

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
RUN = "stability_epoch7_lr1e4_v1"
EXPECTED = "2db99d179185190fcd5b20686c30e7aba034313616d177dae7b54c85a94f8431"
selection = json.loads((ROOT / f"outputs/{RUN}/summary.json").read_text())
weights = ROOT / f"checkpoints/{RUN}/best.pt"
digest = hashlib.sha256(weights.read_bytes()).hexdigest()
assert digest == EXPECTED == selection["best_sha256"]
assert selection["completed_extra_epochs"] == 10
assert selection["best_extra_epoch"] == 10
if not torch.cuda.is_available():
    raise RuntimeError("GPU 연결이 필요합니다.")
manifest = json.loads((ROOT / "outputs/development/cache_manifest.json").read_text())
ids = [f"{i:04d}" for i in range(801,841)]
assert manifest["image_ids"] == ids
DEST = ROOT / f"outputs/development/{RUN}/srcnn_cache"
DEST.mkdir(parents=True, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model = SRCNN().float()
model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model_state_dict"], strict=True)
model = model.cuda().eval()
new = reused = 0
for index, image_id in enumerate(ids, 1):
    data = torch.load(Path(manifest["cache_folder"]) / f"{image_id}.pt", map_location="cpu", weights_only=True)
    assert data["image_id"] == image_id
    assert data["provenance"] == manifest["provenance"]
    provenance = {"srcnn_sha256": digest, "source_provenance": data["provenance"],
        "input_sha256": data["input_sha256"], "pytorch_version": str(torch.__version__),
        "fp32": True, "tf32": False}
    path = DEST / f"{image_id}.pt"
    if path.exists():
        cached = torch.load(path, map_location="cpu", weights_only=True)
        assert cached["image_id"] == image_id and cached["provenance"] == provenance
        y = cached["srcnn_y"]
        reused += 1
    else:
        up = F.interpolate(data["lr_y"], size=data["hr_y"].shape[-2:], mode="bicubic", align_corners=False, antialias=False)
        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
            raw = model(up.cuda(), padded=True).cpu()
        assert torch.isfinite(raw).all().item()
        y = raw.clamp(16/255,235/255)
        assert y.shape == data["hr_y"].shape
        temp = path.with_suffix(".pt.tmp")
        torch.save({"image_id": image_id, "provenance": provenance, "srcnn_y": y}, temp)
        temp.replace(path)
        new += 1
        del raw, up
    assert y.dtype == torch.float32 and y.shape == data["hr_y"].shape
    assert torch.isfinite(y).all().item()
    print(f"{index}/40 {image_id}: checked", flush=True)
record = {"image_ids": ids, "srcnn_sha256": digest, "source_manifest": str(ROOT / "outputs/development/cache_manifest.json"),
    "source_provenance": manifest["provenance"], "cache_folder": str(DEST),
    "pytorch_version": str(torch.__version__), "fp32": True, "tf32": False,
    "scope": "development only; no final images evaluated"}
record_path = DEST.parent / "cache_manifest.json"
temp = record_path.with_suffix(".json.tmp")
temp.write_text(json.dumps(record, indent=2), encoding="utf-8")
temp.replace(record_path)
print("Cached development images: 40/40")
print(f"New: {new}, reused: {reused}")
print(f"SRCNN SHA-256: {digest}")
print(f"Cache folder: {DEST}")
print(f"Manifest: {record_path}")
del model
