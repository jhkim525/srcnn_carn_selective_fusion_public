"""최종 점수와 paired bootstrap 구간을 논문용 그림으로 저장한다."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
BASE = ROOT/"outputs/final_stability_v1"
sp = BASE/"summary.json"
summary = json.loads(sp.read_text())
stats = json.loads((BASE/"paired_statistics.json").read_text())
assert stats["summary_sha256"] == hashlib.sha256(sp.read_bytes()).hexdigest()
assert stats["config_sha256"] == summary["provenance"]["config_sha256"] == "73febdb2f593cc10f20e4bfdbbd27b72ad4f1b23a4164602f44ab22b112f0754"
assert len(summary["image_ids"]) == 60
OUT = BASE/"figures"
OUT.mkdir(parents=True,exist_ok=True)
names = ["bicubic","srcnn","carn","equal_blend","fixed_blend","image_rule","patch_rule","image_oracle","patch_oracle"]
labels = ["Bicubic","SRCNN","CARN","50:50 blend","3:97 blend","Image rule","Patch rule","Image oracle*","Patch oracle*"]
colors = ["#969696","#6495c9","#333333","#e6aa56","#268a80","#ba94cf","#7460a2","#aaaaaa","#cf6b58"]
fig,axes = plt.subplots(1,2,figsize=(13,5.5),layout="constrained")
for ax,key in zip(axes,("6","96")):
    means = summary["masks"][key]["mean_psnr_db"]
    values = [means[n] for n in names]
    y = np.arange(len(names))
    ax.barh(y,values,color=colors)
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    ax.set_xlim(0,36)
    for j,v in enumerate(values):
        ax.text(v+0.12,j,f"{v:.6f}",va="center",fontsize=9)
    ax.set_xlabel("Image-mean Y-PSNR (dB)")
    ax.set_title(f"Final60 | HR border {key}")
fig.suptitle("Frozen SRCNN–CARN comparison\n*Oracles use HR; image/patch rules always select CARN",fontsize=12)
p1 = OUT/"final60_mean_psnr.png"
fig.savefig(p1,dpi=250); fig.savefig(p1.with_suffix(".pdf"))
plt.show()

comparisons = ["fixed_blend_minus_carn","image_rule_minus_carn","patch_rule_minus_carn","patch_oracle_minus_carn"]
short = ["3:97 blend","Image rule","Patch rule","Patch oracle (HR)"]
fig,axes = plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
for ax,key in zip(axes,("6","96")):
    rows = stats["masks"][key]["comparisons"]
    for j,name in enumerate(comparisons):
        row = rows[name]
        mean = row["mean_delta_db"]
        lo,hi = row["ci95_percentile_db"]
        # Interval lines handle percentile intervals without assuming mean lies inside.
        ax.hlines(j,lo,hi,color=colors[[4,5,6,8][j]],linewidth=2)
        ax.plot([lo,hi],[j,j],"|",color=colors[[4,5,6,8][j]],markersize=8)
        ax.plot(mean,j,"o",color=colors[[4,5,6,8][j]])
        ax.text(0.97,j+0.23,f"{mean:+.6f} [{lo:+.6f}, {hi:+.6f}]",transform=ax.get_yaxis_transform(),ha="right",fontsize=8)
        assert math.isclose(mean,summary["masks"][key]["mean_psnr_db"][name.removesuffix("_minus_carn")]-summary["masks"][key]["mean_psnr_db"]["carn"],abs_tol=1e-10)
    ax.axvline(0,color="black",linewidth=0.8)
    ax.set_yticks(range(4),short)
    ax.set_ylim(3.65,-0.55)
    ax.set_xlim(-0.0035,0.012)
    ax.grid(axis="x",alpha=0.2)
    ax.set_title(f"HR border {key}")
    ax.set_xlabel("Mean difference vs CARN (dB)")
fig.suptitle("Final60: small differences vs CARN (zoomed axis)\nPointwise 95% paired-bootstrap percentile CI; 10,000 resamples",fontsize=12)
p2 = OUT/"final60_gains_ci.png"
fig.savefig(p2,dpi=250);fig.savefig(p2.with_suffix(".pdf"))
plt.show()
meta = {"summary_sha256":hashlib.sha256(sp.read_bytes()).hexdigest(),
    "statistics_sha256":hashlib.sha256((BASE/"paired_statistics.json").read_bytes()).hexdigest(),
    "figures":[str(p1),str(p2)],"note":"CI plot intentionally zoomed; oracle uses HR; constant rules identical to CARN"}
(OUT/"final60_figures.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
print(f"Mean PSNR figure: {p1}")
print(f"Gain and CI figure: {p2}")
print("PDF versions: saved alongside PNG files")
