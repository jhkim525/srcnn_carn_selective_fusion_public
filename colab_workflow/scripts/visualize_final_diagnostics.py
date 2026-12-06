"""최종 캐시에서 첫 영상 외곽 진단과 최대 oracle 기회 사례를 시각화한다."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import torch
import matplotlib.pyplot as plt

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
BASE = ROOT/"outputs/final_stability_v1"
summary_path = BASE/"summary.json"
summary = json.loads(summary_path.read_text())
cost = json.loads((BASE/"boundary_cost_analysis.json").read_text())
assert summary["provenance"]["config_sha256"]==cost["config_sha256"]=="73febdb2f593cc10f20e4bfdbbd27b72ad4f1b23a4164602f44ab22b112f0754"
OUT = BASE/"figures"
OUT.mkdir(parents=True,exist_ok=True)
def load(image_id):
    data = torch.load(BASE/f"cache/{image_id}.pt",map_location="cpu",weights_only=True)
    assert data["image_id"]==image_id and data["provenance"]==summary["provenance"]
    return data
# Deterministic first final image, rather than searching for the largest edge error.
data = load("0841")
truth = data["hr_y"][0,0].double()
a,b = data["srcnn_y"][0,0].double(),data["carn_y"][0,0].double()
h,w = truth.shape
yy,xx = torch.arange(h).view(-1,1),torch.arange(w).view(1,-1)
distance = torch.minimum(torch.minimum(yy,h-1-yy),torch.minimum(xx,w-1-xx))
profiles = {}
for name,pred in (("SRCNN",a),("CARN",b)):
    error = (pred-truth).square()
    profiles[name]=[error[distance==d].mean().item() for d in range(121)]
fig,axes = plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
for ax,limit in zip(axes,(120,24)):
    for name,color in (("SRCNN","#4389bd"),("CARN","#cf7058")):
        ax.semilogy(range(limit+1),np.maximum(profiles[name][:limit+1],1e-15),label=name,color=color)
    ax.axvline(6,color="black",linestyle="--",label="Primary exclusion = 6")
    if limit==120:
        ax.axvline(96,color="gray",linestyle=":",label="Sensitivity exclusion = 96")
    ax.set_xlabel("Distance from image edge (HR pixels; outermost = 0)")
    ax.set_ylabel("Mean squared Y error (log scale)")
    ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle("0841: error vs distance from outer edge | first final image, descriptive only")
p1 = OUT/"0841_boundary_profile.png"
fig.savefig(p1,dpi=250);fig.savefig(p1.with_suffix(".pdf"));plt.show()
# Deliberately post-hoc: choose largest image oracle gain, then largest missed patch SSE.
rows = summary["masks"]["6"]["images"]
best = sorted(rows,key=lambda r:(-(r["psnr_db"]["patch_oracle"]-r["psnr_db"]["carn"]),r["image_id"]))[0]
image_id = best["image_id"]
row = json.loads((BASE/f"border_006/{image_id}.json").read_text())
patch = max(row["patches"],key=lambda p:p["carn_sse"]-min(p["srcnn_sse"],p["carn_sse"]))
assert patch["srcnn_sse"] < patch["carn_sse"]
data = load(image_id)
y,x,y1,x1 = patch["lr_box"]
region = (slice(y*4,y1*4),slice(x*4,x1*4))
t = data["hr_y"][0,0].double()[region]
a = data["srcnn_y"][0,0].double()[region]
b = data["carn_y"][0,0].double()[region]
h,w = data["hr_y"].shape[-2:]
yy,xx = torch.arange(y*4,y1*4).view(-1,1),torch.arange(x*4,x1*4).view(1,-1)
valid = (yy>=6)&(yy<h-6)&(xx>=6)&(xx<w-6)
assert int(valid.sum())==patch["valid_pixels"]
assert math.isclose((a[valid]-t[valid]).square().sum().item(),patch["srcnn_sse"],rel_tol=1e-10,abs_tol=1e-8)
assert math.isclose((b[valid]-t[valid]).square().sum().item(),patch["carn_sse"],rel_tol=1e-10,abs_tol=1e-8)
fig,axes = plt.subplots(2,3,figsize=(11,7.4),layout="constrained")
for ax,title,value in zip(axes[0],("HR","SRCNN","CARN = frozen rule"),(t,a,b)):
    ax.imshow(value.numpy(),cmap="gray",vmin=16/255,vmax=235/255,interpolation="nearest")
    ax.set_title(title);ax.axis("off")
errs = [np.ma.array((v-t).abs().numpy(),mask=~valid.numpy()) for v in (a,b)]
vmax = max(float(e.max()) for e in errs)
for ax,title,error in zip(axes[1,:2],("SRCNN absolute Y error","CARN absolute Y error"),errs):
    im=ax.imshow(error,cmap="magma",vmin=0,vmax=vmax,interpolation="nearest")
    ax.set_title(title);ax.axis("off")
fig.colorbar(im,ax=list(axes[1,:2]),shrink=.75,label="Absolute Y error (shared scale)")
delta = np.ma.array(((b-t).square()-(a-t).square()).numpy(),mask=~valid.numpy())
lim = max(float(np.max(np.abs(delta))),1e-12)
im=axes[1,2].imshow(delta,cmap="RdBu_r",vmin=-lim,vmax=lim,interpolation="nearest")
axes[1,2].set_title("CARN squared error minus SRCNN\nRed: SRCNN better / Blue: CARN better",fontsize=10)
axes[1,2].axis("off");fig.colorbar(im,ax=axes[1,2],shrink=.75)
fig.suptitle(f"{image_id}: post-hoc largest oracle-gain image, highest missed-SSE patch\nLR box [{y}, {x}, {y1}, {x1}]; not a representative or deployable HR-free selection",fontsize=11)
p2 = OUT/f"{image_id}_oracle_opportunity.png"
fig.savefig(p2,dpi=250);fig.savefig(p2.with_suffix(".pdf"));plt.show()
# Context and explicitly contrast-stretched views; same limits for all crops.
from matplotlib.patches import Rectangle
low = min(float(v.min()) for v in (t,a,b))
high = max(float(v.max()) for v in (t,a,b))
if high-low < 1e-8:
    high = low+1e-8
fig,axes = plt.subplots(1,4,figsize=(14,4),layout="constrained")
axes[0].imshow(data["hr_y"][0,0].numpy(),cmap="gray",vmin=16/255,vmax=235/255)
axes[0].add_patch(Rectangle((x*4,y*4),(x1-x)*4,(y1-y)*4,fill=False,edgecolor="#ff9f1c",linewidth=2))
axes[0].set_title(f"{image_id} HR: crop location")
axes[0].axis("off")
for ax,title,value in zip(axes[1:],("HR: shared contrast","SRCNN: shared contrast","CARN: shared contrast"),(t,a,b)):
    image = ax.imshow(value.numpy(),cmap="gray",vmin=low,vmax=high,interpolation="nearest")
    ax.set_title(title,fontsize=10);ax.axis("off")
fig.colorbar(image,ax=list(axes[1:]),shrink=.7,label="Y value (shared display range)")
fig.suptitle(f"Post-hoc oracle opportunity: context + display-only contrast stretch\nShared Y range [{low:.6f}, {high:.6f}]; image data and evaluation unchanged",fontsize=11)
p3 = OUT/f"{image_id}_oracle_context_contrast.png"
fig.savefig(p3,dpi=250);fig.savefig(p3.with_suffix(".pdf"));plt.show()
positive = sum(p["oracle_regret"]["6"]["srcnn_winning_patches"] for p in cost["images"])
count = sum(p["oracle_regret"]["6"]["valid_patches"] for p in cost["images"])
meta = {"summary_sha256":hashlib.sha256(summary_path.read_bytes()).hexdigest(),"edge_image_id":"0841",
    "edge_profiles_mse":profiles,"opportunity_image_id":image_id,"selected_patch":patch,
    "selection_policy":"post-hoc maximum primary image oracle gain, then max missed SSE patch",
    "primary_srcnn_winning_patches":positive,"primary_valid_patches":count,"primary_srcnn_win_fraction":positive/count,
    "shared_display_y_range":[low,high],"figures":[str(p1),str(p2),str(p3)],"scope":"illustrative diagnosis; no model/rule retuning or causal inference"}
(OUT/"final_diagnostics.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
print(f"SRCNN-better primary patches: {positive}/{count} ({positive/count:.4%})")
print(f"Post-hoc opportunity image: {image_id}; LR box: {patch['lr_box']}")
print(f"Boundary figure: {p1}")
print(f"Opportunity figure: {p2}")
print(f"Context and contrast figure: {p3}")
print("PDF versions: saved alongside PNG files")
