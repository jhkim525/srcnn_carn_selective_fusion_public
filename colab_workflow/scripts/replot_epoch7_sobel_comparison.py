"""저장된 Sobel 검증 결과의 제목·0값 표시가 겹치지 않도록 다시 그린다."""

from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

BASE = Path("/content/drive/MyDrive/SRCNN_CARN/outputs/development/srcnn_epoch_0007")
cv = json.loads((BASE/"sobel_5fold_diagnostic.json").read_text())
median = json.loads((BASE/"sobel_median_summary.json").read_text())
baseline = cv["baseline_carn_mean"]
labels = ["CARN", "Median rule", "Image Sobel CV", "Patch Sobel CV"]
gains = np.array([0.0, median["mean_psnr"]["rule"]-baseline,
                 cv["methods"]["image"]["gain_vs_carn_db"], cv["methods"]["patch"]["gain_vs_carn_db"]])
fig,ax = plt.subplots(figsize=(9,5),layout="constrained")
ax.bar(labels,gains,color=["#777777","#d95f50","#e8a23a","#2979ff"],width=0.6)
ax.axhline(0,color="#333333",linewidth=1)
lower = min(float(gains.min())-0.10,-0.12)
upper = max(float(gains.max())+0.12,0.12)
ax.set_ylim(lower,upper)
for index,value in enumerate(gains):
    ax.annotate(f"{value:+.6f}",xy=(index,value),
        xytext=(0,9 if value>=0 else -12),textcoords="offset points",
        ha="center",va="bottom" if value>=0 else "top",fontsize=11)
ax.set_ylabel("Mean PSNR difference vs CARN (dB)")
ax.set_title("Sobel selection: fixed median vs image-wise 5-fold CV\nSRCNN epoch 7 | exploratory development40",fontsize=13,pad=16)
ax.spines[["top","right"]].set_visible(False)
ax.grid(axis="y",alpha=0.2)
ax.set_axisbelow(True)
path = BASE/"development40_sobel_rule_comparison.png"
fig.savefig(path,dpi=200)
fig.savefig(path.with_suffix(".pdf"))
plt.show()
print(f"Figure: {path}")
print(f"PDF: {path.with_suffix('.pdf')}")
