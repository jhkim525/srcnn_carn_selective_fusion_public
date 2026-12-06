"""최종 캐시에서 외곽·격자·잔여 패치와 상수 선택의 oracle 대비 비용을 진단한다."""
from pathlib import Path
import json
import hashlib
import math
import torch

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
BASE = ROOT/"outputs/final_stability_v1"
config_path = ROOT/"configs/final_evaluation_stability_v1.json"
config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
assert config_sha=="73febdb2f593cc10f20e4bfdbbd27b72ad4f1b23a4164602f44ab22b112f0754"
config = json.loads(config_path.read_text())
summary = json.loads((BASE/"summary.json").read_text())
assert summary["provenance"]["config_sha256"]==config_sha
ids = [f"{i:04d}" for i in range(841,901)]
assert summary["image_ids"]==ids
regions = ["excluded_outer_6","valid_outer_band_6_to_96","inner96_grid_band","inner96_non_grid","primary_remainder"]
pool = {r:{"pixels":0,"srcnn_sse":0.0,"carn_sse":0.0} for r in regions}
all_images = []
all_costs = []
for index,image_id in enumerate(ids,1):
    data = torch.load(BASE/f"cache/{image_id}.pt",map_location="cpu",weights_only=True)
    assert data["image_id"]==image_id and data["provenance"]==summary["provenance"]
    truth = data["hr_y"][0,0].double()
    ea = (data["srcnn_y"][0,0].double()-truth).square()
    eb = (data["carn_y"][0,0].double()-truth).square()
    h,w = truth.shape
    lh,lw = data["lr_y"].shape[-2:]
    yy,xx = torch.arange(h).view(-1,1),torch.arange(w).view(1,-1)
    distance = torch.minimum(torch.minimum(yy,h-1-yy),torch.minimum(xx,w-1-xx))
    primary = distance>=6
    inner = distance>=96
    grid = torch.zeros((h,w),dtype=torch.bool)
    # Four-HR-pixel band: two pixels on either side of each internal LR32 line.
    for y in range(128,h,128):
        grid[max(0,y-2):min(h,y+2),:] = True
    for x in range(128,w,128):
        grid[:,max(0,x-2):min(w,x+2)] = True
    remainder = torch.zeros_like(grid)
    if lh%32:
        remainder[(lh//32)*128:,:]=True
    if lw%32:
        remainder[:,(lw//32)*128:]=True
    masks = {"excluded_outer_6":~primary,"valid_outer_band_6_to_96":primary&~inner,
        "inner96_grid_band":inner&grid,"inner96_non_grid":inner&~grid,
        "primary_remainder":primary&remainder}
    assert int((masks["valid_outer_band_6_to_96"]|inner).sum())==int(primary.sum())
    regional = {}
    for name,mask in masks.items():
        n = int(mask.sum())
        sa,sb = ea[mask].sum().item(),eb[mask].sum().item()
        pool[name]["pixels"]+=n;pool[name]["srcnn_sse"]+=sa;pool[name]["carn_sse"]+=sb
        regional[name]={"pixels":n,"srcnn_sse":sa,"carn_sse":sb}
    per_mask = {}
    for border in (6,96):
        row = json.loads((BASE/f"border_{border:03d}/{image_id}.json").read_text())
        assert row["image_id"]==image_id and row["provenance"]==summary["provenance"]
        costs = [max(0.0,p["carn_sse"]-min(p["srcnn_sse"],p["carn_sse"])) for p in row["patches"]]
        missed = math.fsum(costs)
        assert math.isclose(missed,row["sse"]["carn"]-row["sse"]["patch_oracle"],rel_tol=1e-9,abs_tol=1e-8)
        per_mask[str(border)]={"oracle_regret_sse":missed,
            "srcnn_winning_patches":sum(p["srcnn_sse"]<p["carn_sse"] for p in row["patches"]),
            "valid_patches":len(costs)}
        if border==6:
            all_costs.extend(costs)
    all_images.append({"image_id":image_id,"regions":regional,"oracle_regret":per_mask})
    print(f"Boundary/cost analysis: {index}/60 {image_id}",flush=True)
for name,row in pool.items():
    n=row["pixels"]
    row["srcnn_mse"] = row["srcnn_sse"]/n if n else None
    row["carn_mse"] = row["carn_sse"]/n if n else None
    print(f"{name}: pixels={n}, SRCNN MSE={row['srcnn_mse']}, CARN MSE={row['carn_mse']}")
ordered = sorted(all_costs,reverse=True)
k = max(1,math.ceil(len(ordered)*0.10))
total = math.fsum(ordered)
share = math.fsum(ordered[:k])/total if total else 0.0
report = {"config_sha256":config_sha,"regions":pool,"images":all_images,
    "region_definition":"first four regions partition full image; remainder is a separate overlapping subset of primary mask; grid band is +/-2 HR pixels around internal LR32 lines",
    "aggregation":"pixel-pooled MSE for regional diagnosis; different from image-equal mean PSNR",
    "transition_boundaries":0,"transition_note":"frozen patch rule uses CARN everywhere, so no SRCNN/CARN transition boundary exists; grid bands alone are not stitching artifacts",
    "primary_oracle_regret_sse":total,"top10_percent_patch_count":k,"top10_percent_regret_share":share,
    "cost_note":"constant CARN SSE minus patch oracle SSE; misses SRCNN-better patches, not a nonconstant routing failure",
    "scope":"post-hoc diagnostic of frozen outputs; no retuning"}
path = BASE/"boundary_cost_analysis.json"
temp = path.with_suffix(".json.tmp")
temp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8");temp.replace(path)
print("Model-transition boundaries: 0 (constant CARN rule)")
print(f"Primary oracle regret SSE: {total:.9f}")
print(f"Top 10% patches share of regret: {share:.6%}")
print(f"Report: {path}")
