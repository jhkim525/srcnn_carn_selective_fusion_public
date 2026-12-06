"""개발 LR32 패치별 혼합 비율의 HR 기반 상한을 계산한다. 실제 LR 규칙이 아니다."""
from pathlib import Path
import hashlib
import json
import math
import torch

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
BASE = ROOT/"outputs/development/stability_epoch7_lr1e4_v1"
DEST = BASE/"spatial_blend/oracle_lr32"
reference = json.loads((BASE/"oracle_lr32/summary.json").read_text())
blend = json.loads((BASE/"fixed_blend/summary.json").read_text())
assert reference["provenance"]==blend["provenance"]
assert reference["provenance"]["srcnn_sha256"]=="2db99d179185190fcd5b20686c30e7aba034313616d177dae7b54c85a94f8431"
ids = [f"{i:04d}" for i in range(801,841)]
alphas = [i/100 for i in range(101)]
def mixed_sse(sa,sb,cross,alpha):
    value = alpha*alpha*sa+(1-alpha)**2*sb+2*alpha*(1-alpha)*cross
    if value < -1e-9:
        raise ValueError("가중평균 SSE가 음수입니다.")
    return max(0.0,value)
def psnr(sse,n):
    return -10*math.log10(sse/n) if sse>0 else float("inf")
# Known cancellation example: errors +1 and -1 are cancelled at alpha0.5.
assert mixed_sse(1,1,-1,.5)==0
assert mixed_sse(2,3,0,0)==3 and mixed_sse(2,3,0,1)==2
summaries = {}
for border in (6,96):
    key = str(border)
    rows = []
    histogram = [0]*101
    for image_id in ids:
        p = BASE/f"oracle_lr32/border_{border:03d}/{image_id}.json"
        row = json.loads(p.read_text())
        assert row["image_id"]==image_id and row["border_hr"]==border
        patches = []
        for patch in row["patches"]:
            sa,sb,cross = patch["srcnn_sse"],patch["carn_sse"],patch["error_cross_sum"]
            values = [mixed_sse(sa,sb,cross,a) for a in alphas]
            chosen = min(range(101),key=lambda i:values[i])
            assert values[chosen] <= min(sa,sb)+1e-8
            histogram[chosen]+=1
            patches.append({"lr_box":patch["lr_box"],"alpha_srcnn":alphas[chosen],
                "valid_pixels":patch["valid_pixels"],"blend_sse":values[chosen]})
        total = math.fsum(p["blend_sse"] for p in patches)
        fixed_alpha = blend["masks"][key]["full_fit_alpha"]
        fixed_sse = math.fsum(mixed_sse(p["srcnn_sse"],p["carn_sse"],p["error_cross_sum"],fixed_alpha) for p in row["patches"])
        assert total <= fixed_sse+1e-8 and total <= row["patch_oracle_sse"]+1e-8
        # Independent direct composite check on one development image per mask.
        if image_id=="0801":
            manifest = json.loads((ROOT/"outputs/development/cache_manifest.json").read_text())
            new_manifest = json.loads((BASE/"cache_manifest.json").read_text())
            data = torch.load(Path(manifest["cache_folder"])/"0801.pt",map_location="cpu",weights_only=True)
            cached = torch.load(Path(new_manifest["cache_folder"])/"0801.pt",map_location="cpu",weights_only=True)
            assert cached["provenance"]["srcnn_sha256"]==reference["provenance"]["srcnn_sha256"]
            assert cached["provenance"]["input_sha256"]==data["input_sha256"]
            assert data["provenance"]==manifest["provenance"]==cached["provenance"]["source_provenance"]
            truth = data["hr_y"][0,0].double()
            a,b = cached["srcnn_y"][0,0].double(),data["carn_y"][0,0].double()
            composite = b.clone()
            for patch in patches:
                y,x,y1,x1 = patch["lr_box"]; alpha=patch["alpha_srcnn"]
                r = (slice(y*4,y1*4),slice(x*4,x1*4))
                composite[r]=alpha*a[r]+(1-alpha)*b[r]
            direct = (composite[border:-border,border:-border]-truth[border:-border,border:-border]).square().sum().item()
            assert math.isclose(direct,total,rel_tol=1e-10,abs_tol=1e-8)
            del data,cached,truth,a,b,composite
        score = psnr(total,row["valid_pixels"])
        record = {"image_id":image_id,"spatial_blend_oracle_psnr":score,
            "carn_psnr":row["carn_psnr"],"hard_patch_oracle_psnr":row["patch_oracle_psnr"],
            "fixed_blend_psnr":psnr(fixed_sse,row["valid_pixels"]),"spatial_blend_sse":total}
        rows.append(record)
        folder = DEST/f"border_{border:03d}";folder.mkdir(parents=True,exist_ok=True)
        (folder/f"{image_id}.json").write_text(json.dumps({**record,"patches":patches},indent=2),encoding="utf-8")
    mean = math.fsum(r["spatial_blend_oracle_psnr"] for r in rows)/40
    gains = [r["spatial_blend_oracle_psnr"]-r["carn_psnr"] for r in rows]
    ordered = sorted(range(40),key=lambda i:(-gains[i],ids[i]))
    summaries[key]={"mean_oracle_psnr":mean,"gain_vs_carn_db":math.fsum(gains)/40,
        "gain_vs_fixed_blend_db":math.fsum(r["spatial_blend_oracle_psnr"]-r["fixed_blend_psnr"] for r in rows)/40,
        "gain_vs_hard_patch_oracle_db":math.fsum(r["spatial_blend_oracle_psnr"]-r["hard_patch_oracle_psnr"] for r in rows)/40,
        "top2_excluded_mean_gain_db":math.fsum(gains[i] for i in ordered[2:])/38,
        "top2_excluded_ids":[ids[i] for i in ordered[:2]],"alpha_patch_histogram":histogram,"images":rows}
    r=summaries[key]
    print(f"HR border {border}: spatial blend oracle={mean:.6f} dB")
    print(f"  Gain vs CARN: {r['gain_vs_carn_db']:+.6f} dB")
    print(f"  Gain vs fixed blend: {r['gain_vs_fixed_blend_db']:+.6f} dB; vs hard patch oracle: {r['gain_vs_hard_patch_oracle_db']:+.6f} dB")
    print(f"  Top-2 excluded gain vs CARN: {r['top2_excluded_mean_gain_db']:+.6f} dB")
path = DEST/"summary.json"
path.write_text(json.dumps({"provenance":reference["provenance"],"patch_lr":32,"alpha_grid":alphas,
    "masks":summaries,"scope":"HR-informed upper bound for patchwise constant grid-alpha mixing; not LR-only performance or a bound for other mixing families",
    "checks":"0801 direct composite SSE matches quadratic sum for both masks",
    "final_images_read":False},indent=2,allow_nan=False),encoding="utf-8")
print("Direct composite checks: OK (0801, both masks)")
print("Final images read: False")
print(f"Saved: {path}")
