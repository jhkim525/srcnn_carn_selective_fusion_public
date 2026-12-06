"""변경하지 않은 LR Sobel 중앙값 규칙을 epoch7·개발40장에서 진단한다."""

from pathlib import Path
import hashlib
import json
import math
import numpy as np
import matplotlib.pyplot as plt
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
if not torch.cuda.is_available():
    raise RuntimeError("GPU 연결이 필요합니다.")
selection = json.loads((ROOT/"outputs/full/selection_epochs_1_to_8.json").read_text())
manifest = json.loads((ROOT/"outputs/development/cache_manifest.json").read_text())
ids = [f"{i:04d}" for i in range(801,841)]
assert manifest["image_ids"] == ids and selection["selected_epoch"] == 7
weights = Path(selection["selected_copy"])
digest = hashlib.sha256(weights.read_bytes()).hexdigest()
assert digest == selection["selected_sha256"]
model = SRCNN().float()
model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["model_state_dict"],strict=True)
model = model.cuda().eval()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEST = ROOT/"outputs/development/srcnn_epoch_0007"
CACHE = DEST/"srcnn_cache"
CACHE.mkdir(parents=True,exist_ok=True)
kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]],dtype=torch.float32).view(1,1,3,3)/8
ky = kx.transpose(-1,-2)

def score(sse,count):
    return -10*math.log10(sse/count) if sse>0 else float("inf")

results = []
for index,image_id in enumerate(ids,1):
    data = torch.load(Path(manifest["cache_folder"])/f"{image_id}.pt",map_location="cpu",weights_only=True)
    assert data["image_id"] == image_id and data["provenance"] == manifest["provenance"]
    provenance = {"srcnn_sha256":digest,"source_provenance":data["provenance"],
        "input_sha256":data["input_sha256"],"pytorch_version":str(torch.__version__),
        "fp32":True,"tf32":False}
    cached_path = CACHE/f"{image_id}.pt"
    if cached_path.exists():
        cached = torch.load(cached_path,map_location="cpu",weights_only=True)
        if cached["provenance"] != provenance or cached["image_id"] != image_id:
            raise RuntimeError(f"{image_id}: 새 SRCNN 캐시 조건이 다릅니다.")
        new_y = cached["srcnn_y"]
    else:
        up = F.interpolate(data["lr_y"],size=data["hr_y"].shape[-2:],mode="bicubic",align_corners=False,antialias=False)
        with torch.inference_mode(),torch.autocast(device_type="cuda",enabled=False):
            raw = model(up.cuda(),padded=True).cpu()
        if not torch.isfinite(raw).all().item():
            raise RuntimeError(f"{image_id}: 유한하지 않은 출력")
        new_y = raw.clamp(16/255,235/255)
        temporary = cached_path.with_suffix(".pt.tmp")
        torch.save({"image_id":image_id,"provenance":provenance,"srcnn_y":new_y},temporary)
        temporary.replace(cached_path)
        del raw,up
    truth = data["hr_y"][0,0].double()
    a,b = new_y[0,0].double(),data["carn_y"][0,0].double()
    assert a.shape == b.shape == truth.shape
    assert torch.isfinite(a).all().item() and torch.isfinite(b).all().item()
    lr = data["lr_y"].float()
    padded = F.pad(lr,(1,1,1,1),mode="reflect")
    gradient = torch.sqrt(F.conv2d(padded,kx).square()+F.conv2d(padded,ky).square())[0,0]
    lh,lw = lr.shape[-2:]
    ea,eb = (a-truth).square(),(b-truth).square()
    mask = torch.zeros_like(truth,dtype=torch.bool)
    mask[6:-6,6:-6] = True
    count = int(mask.sum().item())
    patches = []
    for y in range(0,lh,32):
        for x in range(0,lw,32):
            y1,x1 = min(y+32,lh),min(x+32,lw)
            region = (slice(y*4,y1*4),slice(x*4,x1*4))
            valid = mask[region]
            n = int(valid.sum().item())
            if n:
                patches.append({"lr_box":[y,x,y1,x1],"valid_pixels":n,
                    "sobel":gradient[y:y1,x:x1].mean().item(),
                    "srcnn_sse":ea[region][valid].sum().item(),
                    "carn_sse":eb[region][valid].sum().item()})
    threshold = float(np.median([p["sobel"] for p in patches]))
    sa,sb = ea[mask].sum().item(),eb[mask].sum().item()
    assert sum(p["valid_pixels"] for p in patches) == count
    for name,total in (("srcnn",sa),("carn",sb)):
        assert math.isclose(math.fsum(p[f"{name}_sse"] for p in patches),total,rel_tol=1e-10,abs_tol=1e-8)
    rule_sse = math.fsum(p["srcnn_sse"] if p["sobel"]<=threshold else p["carn_sse"] for p in patches)
    oracle_sse = math.fsum(min(p["srcnn_sse"],p["carn_sse"]) for p in patches)
    row = {"image_id":image_id,"threshold":threshold,"valid_pixels":count,
        "srcnn_psnr":score(sa,count),"carn_psnr":score(sb,count),
        "rule_psnr":score(rule_sse,count),"oracle_psnr":score(oracle_sse,count),
        "srcnn_selected_patches":sum(p["sobel"]<=threshold for p in patches),
        "srcnn_winning_patches":sum(p["srcnn_sse"]<p["carn_sse"] for p in patches),
        "patch_count":len(patches)}
    row["gain_vs_carn_db"] = row["rule_psnr"]-row["carn_psnr"]
    results.append(row)
    (DEST/f"{image_id}_median_rule.json").write_text(json.dumps({**row,"patches":patches},indent=2),encoding="utf-8")
    print(f"{index}/40 {image_id}: rule minus CARN={row['gain_vs_carn_db']:+.6f} dB",flush=True)

means = {name:math.fsum(r[f"{name}_psnr"] for r in results)/40 for name in ("srcnn","carn","rule","oracle")}
summary = {"srcnn_sha256":digest,"carn_sha256":manifest["provenance"]["carn_sha256"],
    "rule":"low Sobel <= per-image patch median: SRCNN; high Sobel: CARN",
    "patch_lr":32,"border_hr":6,"mean_psnr":means,"images":results,
    "scope":"exploratory development test after inspecting 0801; not final or held-out evaluation"}
path = DEST/"sobel_median_summary.json"
path.write_text(json.dumps(summary,indent=2),encoding="utf-8")
fig,ax = plt.subplots(figsize=(13,4),layout="constrained")
ax.bar(ids,[r["gain_vs_carn_db"] for r in results],color=["#2979ff" if r["gain_vs_carn_db"]>0 else "#d95f50" for r in results])
ax.axhline(0,color="black",linewidth=1)
ax.set_ylabel("Rule minus CARN PSNR (dB)")
ax.set_title("Fixed Sobel-median rule | SRCNN epoch 7 | exploratory development40")
ax.tick_params(axis="x",labelrotation=90)
png = DEST/"development40_sobel_median_gains.png"
fig.savefig(png,dpi=200)
fig.savefig(png.with_suffix(".pdf"))
plt.show()
for name,value in means.items():
    print(f"Mean {name} PSNR: {value:.6f} dB")
print(f"Mean rule minus CARN: {means['rule']-means['carn']:+.6f} dB")
print(f"Improved / worsened / tied: {sum(r['gain_vs_carn_db']>0 for r in results)} / {sum(r['gain_vs_carn_db']<0 for r in results)} / {sum(r['gain_vs_carn_db']==0 for r in results)}")
print(f"Summary: {path}")
print(f"Figure: {png}")
del model
