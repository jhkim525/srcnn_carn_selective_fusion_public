"""LR Sobel 두 그룹의 혼합 비율을 학습 fold에서만 맞춰 이미지 단위 검증한다."""
from pathlib import Path
import json
import math
import numpy as np
import torch
import torch.nn.functional as F
ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
BASE = ROOT/"outputs/development/stability_epoch7_lr1e4_v1"
reference = json.loads((BASE/"oracle_lr32/summary.json").read_text())
fixed = json.loads((BASE/"fixed_blend/summary.json").read_text())
manifest = json.loads((ROOT/"outputs/development/cache_manifest.json").read_text())
assert reference["provenance"]==fixed["provenance"]=={**manifest["provenance"],"srcnn_sha256":"2db99d179185190fcd5b20686c30e7aba034313616d177dae7b54c85a94f8431"}
ids = [f"{i:04d}" for i in range(801,841)]
folds = json.loads((ROOT/"configs/development_folds.json").read_text())["folds"]
assert len(folds)==5 and all(len(f)==8 for f in folds) and sorted(i for f in folds for i in f)==ids
alphas = np.arange(101,dtype=np.float64)/100
kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]],dtype=torch.float32).view(1,1,3,3)/8
ky = kx.transpose(-1,-2)
grads = {}
for image_id in ids:
    data = torch.load(Path(manifest["cache_folder"])/f"{image_id}.pt",map_location="cpu",weights_only=True)
    assert data["image_id"]==image_id and data["provenance"]==manifest["provenance"]
    padded = F.pad(data["lr_y"].float(),(1,1,1,1),mode="reflect")
    grads[image_id] = torch.sqrt(F.conv2d(padded,kx).square()+F.conv2d(padded,ky).square())[0,0]
def sse_curve(sa,sb,cross):
    return alphas**2*sa+(1-alphas)**2*sb+2*alphas*(1-alphas)*cross
def score(sse,n):
    if np.any(sse<=0) or not np.isfinite(sse).all():
        raise ValueError("유효한 양의 SSE가 필요합니다.")
    return -10*np.log10(sse/n)
output = {}
for border in (6,96):
    key=str(border)
    records=[]
    for image_id in ids:
        row=json.loads((BASE/f"oracle_lr32/border_{border:03d}/{image_id}.json").read_text())
        assert row["image_id"]==image_id and row["border_hr"]==border
        features=[]
        for p in row["patches"]:
            y,x,y1,x1=p["lr_box"]
            features.append(grads[image_id][y:y1,x:x1].mean().item())
        records.append({"features":np.array(features),"count":row["valid_pixels"],
            "stats":np.array([[p["srcnn_sse"],p["carn_sse"],p["error_cross_sum"]] for p in row["patches"]])})
    counts=np.array([r["count"] for r in records])
    totals=np.stack([r["stats"].sum(axis=0) for r in records])
    global_scores=np.stack([score(sse_curve(*r),counts[j]) for j,r in enumerate(totals)])
    def predict(rule):
        if rule["type"]=="global":
            return global_scores[:,rule["alpha_index"]]
        vals=[]
        for row in records:
            low=row["features"]<=rule["threshold"]
            sl=row["stats"][low].sum(axis=0)
            sh=row["stats"][~low].sum(axis=0)
            v=sse_curve(*sl)[rule["low_alpha_index"]]+sse_curve(*sh)[rule["high_alpha_index"]]
            vals.append(float(score(v,row["count"])))
        return np.array(vals)
    def fit(train):
        ai=int(np.argmax(global_scores[train].mean(axis=0)))
        best={"type":"global","alpha_index":ai,"alpha_srcnn":float(alphas[ai])}
        best_mean=float(global_scores[train,ai].mean())
        values=np.concatenate([records[j]["features"] for j in train])
        for q,threshold in zip(range(10,100,10),np.quantile(values,np.arange(1,10)/10)):
            lo=[];hi=[]
            for j in train:
                r=records[j];mask=r["features"]<=threshold
                lo.append(sse_curve(*r["stats"][mask].sum(axis=0)))
                hi.append(sse_curve(*r["stats"][~mask].sum(axis=0)))
            combined=np.stack(lo)[:,:,None]+np.stack(hi)[:,None,:]
            means=score(combined,counts[train,None,None]).mean(axis=0)
            li,highi=np.unravel_index(int(np.argmax(means)),means.shape)
            val=float(means[li,highi])
            # Exact ties retain the global model, then earlier percentile/alpha pair.
            if val>best_mean:
                best_mean=val
                best={"type":"sobel_two_group","percentile":q,"threshold":float(threshold),
                    "low_alpha_index":int(li),"high_alpha_index":int(highi),
                    "low_alpha_srcnn":float(alphas[li]),"high_alpha_srcnn":float(alphas[highi])}
        assert math.isclose(float(predict(best)[train].mean()),best_mean,abs_tol=1e-9)
        return best,best_mean
    oof=np.empty(40);global_oof=np.empty(40);fits=[]
    print(f"HR border {border}")
    for fi,held in enumerate(folds):
        test=np.array([j for j,i in enumerate(ids) if i in held])
        train=np.array([j for j,i in enumerate(ids) if i not in held])
        rule,training=fit(train)
        oof[test]=predict(rule)[test]
        gi=int(np.argmax(global_scores[train].mean(axis=0)))
        global_oof[test]=global_scores[test,gi]
        fits.append({"fold":fi,"held_out_ids":held,"rule":rule,"train_mean_psnr":training})
        print(f"  Fold {fi}: {rule}")
    old={r["image_id"]:r["oof_psnr"] for r in fixed["masks"][key]["images"]}
    assert all(math.isclose(global_oof[j],old[i],abs_tol=1e-8) for j,i in enumerate(ids))
    carn=global_scores[:,0]
    gain=oof-carn; vs_fixed=oof-global_oof
    rule,training=fit(np.arange(40))
    output[key]={"oof_mean_psnr":float(oof.mean()),"gain_vs_carn_db":float(gain.mean()),
        "gain_vs_global_blend_oof_db":float(vs_fixed.mean()),"folds":fits,"full_fit_rule":rule,
        "full_fit_mean_psnr":training,"improved_vs_carn":int(np.sum(gain>1e-10)),
        "worsened_vs_carn":int(np.sum(gain < -1e-10)),"tied_vs_carn":int(np.sum(np.abs(gain)<=1e-10)),
        "images":[{"image_id":i,"spatial_oof_psnr":float(oof[j]),"global_oof_psnr":float(global_oof[j]),
            "gain_vs_carn_db":float(gain[j]),"gain_vs_global_db":float(vs_fixed[j])} for j,i in enumerate(ids)]}
    r=output[key]
    print(f"  Spatial blend OOF: {oof.mean():.6f} dB")
    print(f"  Gain vs CARN: {gain.mean():+.6f} dB; vs global blend OOF: {vs_fixed.mean():+.6f} dB")
    print(f"  Improved/worsened/tied vs CARN: {r['improved_vs_carn']}/{r['worsened_vs_carn']}/{r['tied_vs_carn']}")
    print(f"  Full-development fit: {rule}")
path=BASE/"spatial_blend/sobel_two_group_5fold.json"
path.parent.mkdir(parents=True,exist_ok=True)
path.write_text(json.dumps({"provenance":reference["provenance"],"folds":folds,"patch_lr":32,
    "feature":"FP32 LR Y; reflect pad1; Sobel /8; magnitude; LR patch mean",
    "alpha_grid":alphas.tolist(),"tie_break":"global first, then ascending percentile and alpha pair",
    "scope":"exploratory development CV; candidate design follows earlier development inspection; no independent final performance",
    "final_images_read":False,"masks":output},indent=2),encoding="utf-8")
print("Global-blend OOF reproduction: OK")
print("Final images read: False")
print(f"Saved: {path}")
