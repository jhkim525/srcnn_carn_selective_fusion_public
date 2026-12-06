"""같은 선택 모델의 이미지·패치 Sobel 규칙을 두 마스크에서 교차검증·재적합한다."""
from pathlib import Path
import json
import math
import numpy as np
import torch
import torch.nn.functional as F
ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
BASE = ROOT / "outputs/development/stability_epoch7_lr1e4_v1"
reference = json.loads((BASE/"oracle_lr32/summary.json").read_text())
manifest = json.loads((ROOT/"outputs/development/cache_manifest.json").read_text())
assert reference["provenance"] == {**manifest["provenance"], "srcnn_sha256":"2db99d179185190fcd5b20686c30e7aba034313616d177dae7b54c85a94f8431"}
ids = [f"{i:04d}" for i in range(801,841)]
folds = json.loads((ROOT/"configs/development_folds.json").read_text())["folds"]
assert len(folds)==5 and all(len(f)==8 for f in folds) and sorted(i for f in folds for i in f)==ids
kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]],dtype=torch.float32).view(1,1,3,3)/8
ky = kx.transpose(-1,-2)
features = {}
for image_id in ids:
    data = torch.load(Path(manifest["cache_folder"])/f"{image_id}.pt",map_location="cpu",weights_only=True)
    assert data["image_id"] == image_id and data["provenance"] == manifest["provenance"]
    lr = data["lr_y"].float()
    padded = F.pad(lr,(1,1,1,1),mode="reflect")
    grad = torch.sqrt(F.conv2d(padded,kx).square()+F.conv2d(padded,ky).square())[0,0]
    features[image_id] = (grad, float(grad.mean().item()))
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


all_masks = {}
for border in (6,96):
    records = {}
    for image_id in ids:
        row = json.loads((BASE/f"oracle_lr32/border_{border:03d}/{image_id}.json").read_text())
        assert row["image_id"]==image_id and row["border_hr"]==border
        patches = row["patches"]
        assert sum(p["valid_pixels"] for p in patches)==row["valid_pixels"]
        grad, image_feature = features[image_id]
        patch_features = []
        for p in patches:
            y,x,y1,x1 = p["lr_box"]
            patch_features.append(grad[y:y1,x:x1].mean().item())
        records[image_id] = {"count":row["valid_pixels"],
            "srcnn":np.array([p["srcnn_sse"] for p in patches]),
            "carn":np.array([p["carn_sse"] for p in patches]),
            "features":np.array(patch_features),"image_feature":image_feature}
    baseline = np.array([score(i,{"type":"constant","model":"carn"},"patch") for i in ids])
    previous = {r["image_id"]:r["carn_psnr"] for r in reference["masks"][str(border)]["images"]}
    assert all(math.isclose(float(baseline[j]),previous[i],abs_tol=1e-8) for j,i in enumerate(ids))
    summaries = {}
    print(f"HR border {border}")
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

    for method in ("patch","image"):
        candidates = candidates_for(ids,method)
        means = [math.fsum(score(i,c,method) for i in ids)/40 for c in candidates]
        best = int(np.argmax(means))
        summaries[method]["full_fit_rule"] = candidates[best]
        summaries[method]["full_fit_mean_psnr"] = means[best]
        print(f"{method} full fit: {candidates[best]}")
    all_masks[str(border)] = summaries
path = BASE/"sobel_5fold_summary.json"
path.write_text(json.dumps({"provenance":reference["provenance"],"folds":folds,
    "patch_lr":32,"masks":all_masks,
    "feature_definition":"FP32 LR Y; reflect pad1; Sobel /8; sqrt(gx^2+gy^2); patch mean; image feature is whole LR mean including all pixels",
    "candidate_policy":"train-only percentiles10..90; both directions; constants",
    "tie_break":"first: CARN constant, SRCNN constant, ascending percentile then low SRCNN/low CARN",
    "scope":"fixed candidate family diagnostic and full-development refit; not final evaluation"},indent=2),encoding="utf-8")
print(f"Summary: {path}")
