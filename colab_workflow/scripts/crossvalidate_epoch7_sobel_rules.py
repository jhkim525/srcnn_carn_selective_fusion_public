"""epoch7의 저장 패치 SSE로 패치·이미지 Sobel 선택 규칙을 5-fold 진단한다."""

from pathlib import Path
import json
import math
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
BASE = ROOT/"outputs/development/srcnn_epoch_0007"
reference = json.loads((BASE/"sobel_median_summary.json").read_text())
folds = json.loads((ROOT/"configs/development_folds.json").read_text())["folds"]
ids = [f"{i:04d}" for i in range(801,841)]
assert len(folds)==5 and sorted(i for fold in folds for i in fold)==ids
records = {}
for image_id in ids:
    row = json.loads((BASE/f"{image_id}_median_rule.json").read_text())
    assert row["image_id"]==image_id and sum(p["valid_pixels"] for p in row["patches"])==row["valid_pixels"]
    patches = row["patches"]
    areas = [(p["lr_box"][2]-p["lr_box"][0])*(p["lr_box"][3]-p["lr_box"][1]) for p in patches]
    records[image_id] = {"count":row["valid_pixels"],
        "srcnn":np.array([p["srcnn_sse"] for p in patches]),
        "carn":np.array([p["carn_sse"] for p in patches]),
        "features":np.array([p["sobel"] for p in patches]),
        "image_feature":float(np.average([p["sobel"] for p in patches],weights=areas))}

def score(image_id,candidate,method):
    row = records[image_id]
    if candidate["type"]=="constant":
        sse = row[candidate["model"]].sum()
    else:
        feature = row["features"] if method=="patch" else row["image_feature"]
        low = feature <= candidate["threshold"]
        use_srcnn = low if candidate["low_model"]=="srcnn" else np.logical_not(low)
        sse = np.where(use_srcnn,row["srcnn"],row["carn"]).sum()
    return -10*math.log10(float(sse)/row["count"])

def candidates_for(train_ids,method):
    features = (np.concatenate([records[i]["features"] for i in train_ids]) if method=="patch"
                else np.array([records[i]["image_feature"] for i in train_ids]))
    candidates = [{"type":"constant","model":"carn"},{"type":"constant","model":"srcnn"}]
    for q,t in zip(range(10,100,10),np.quantile(features,np.arange(1,10)/10)):
        for low_model in ("srcnn","carn"):
            candidates.append({"type":"threshold","quantile_percent":q,
                "threshold":float(t),"low_model":low_model})
    return candidates

baseline = np.array([score(i,{"type":"constant","model":"carn"},"patch") for i in ids])
previous = {r["image_id"]:r["carn_psnr"] for r in reference["images"]}
assert all(math.isclose(float(baseline[j]),previous[i],abs_tol=1e-8) for j,i in enumerate(ids))
summaries = {}
for method in ("patch","image"):
    oof = {}
    fits = []
    for fold_id,test_ids in enumerate(folds):
        train_ids = [i for i in ids if i not in test_ids]
        assert len(train_ids)==32 and len(test_ids)==8
        candidates = candidates_for(train_ids,method)
        train_means = [math.fsum(score(i,c,method) for i in train_ids)/32 for c in candidates]
        chosen_index = int(np.argmax(train_means))
        chosen = candidates[chosen_index]
        for image_id in test_ids:
            oof[image_id] = score(image_id,chosen,method)
        fits.append({"fold":fold_id,"train_ids":train_ids,"held_out_ids":test_ids,
            "chosen":chosen,"training_mean_psnr":train_means[chosen_index],
            "held_out_mean_psnr":math.fsum(oof[i] for i in test_ids)/8})
        print(f"{method} fold {fold_id}: {chosen}")
    values = np.array([oof[i] for i in ids])
    gains = values-baseline
    summaries[method] = {"oof_mean_psnr":float(values.mean()),"gain_vs_carn_db":float(gains.mean()),
        "improved":int(np.sum(gains>1e-10)),"worsened":int(np.sum(gains < -1e-10)),
        "tied":int(np.sum(np.abs(gains)<=1e-10)),"folds":fits,
        "images":[{"image_id":i,"oof_psnr":float(values[j]),"gain_vs_carn_db":float(gains[j])} for j,i in enumerate(ids)]}
    print(f"{method} OOF mean: {values.mean():.6f} dB, gain vs CARN: {gains.mean():+.6f} dB")
    print(f"{method} improved/worsened/tied: {summaries[method]['improved']}/{summaries[method]['worsened']}/{summaries[method]['tied']}")
path = BASE/"sobel_5fold_diagnostic.json"
path.write_text(json.dumps({"srcnn_sha256":reference["srcnn_sha256"],
    "carn_sha256":reference["carn_sha256"],"border_hr":6,"patch_lr":32,
    "candidate_policy":"train-only 10-90 percentiles; both directions; both constants",
    "tie_break":"first candidate: constant CARN, constant SRCNN, ascending quantile then low SRCNN/low CARN",
    "scope":"exploratory development CV after earlier diagnostics; not final evaluation",
    "baseline_carn_mean":float(baseline.mean()),"methods":summaries},indent=2),encoding="utf-8")
fig,ax = plt.subplots(figsize=(7,4),layout="constrained")
labels = ["CARN","Median rule","Image Sobel CV","Patch Sobel CV"]
means = [float(baseline.mean()),reference["mean_psnr"]["rule"],summaries["image"]["oof_mean_psnr"],summaries["patch"]["oof_mean_psnr"]]
bars = ax.bar(labels,np.array(means)-baseline.mean(),color=["#777777","#d95f50","#e8a23a","#2979ff"])
ax.axhline(0,color="black",linewidth=1)
ax.bar_label(bars,labels=[f"{v-baseline.mean():+.6f}" for v in means],padding=4)
ax.set_ylabel("Mean PSNR difference vs CARN (dB)")
ax.set_title("Sobel selection diagnostics | SRCNN epoch 7 | development40")
ax.set_ylim(min(float(np.min(np.array(means)-baseline.mean()))-0.10, -0.12), 0.12)
ax.set_title("Sobel selection diagnostics | SRCNN epoch 7 | development40", pad=18)
png = BASE/"development40_sobel_rule_comparison.png"
fig.savefig(png,dpi=200)
fig.savefig(png.with_suffix(".pdf"))
plt.show()
print(f"Patch minus image OOF: {summaries['patch']['oof_mean_psnr']-summaries['image']['oof_mean_psnr']:+.6f} dB")
print(f"Summary: {path}")
print(f"Figure: {png}")
