"""위치별 blend의 합성 검증·탐색 통계·그림·ZIP을 일괄 생성한다."""
from pathlib import Path
import hashlib
import json
import math
import zipfile
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

ROOT=Path("/content/drive/MyDrive/SRCNN_CARN")
BASE=ROOT/"outputs/development/stability_epoch7_lr1e4_v1"
DEST=BASE/"spatial_blend"
source=DEST/"sobel_two_group_5fold.json"
result=json.loads(source.read_text())
oracle=json.loads((DEST/"oracle_lr32/summary.json").read_text())
manifest=json.loads((ROOT/"outputs/development/cache_manifest.json").read_text())
new_manifest=json.loads((BASE/"cache_manifest.json").read_text())
assert result["provenance"]==oracle["provenance"]=={**manifest["provenance"],"srcnn_sha256":new_manifest["srcnn_sha256"]}
assert new_manifest["srcnn_sha256"]=="2db99d179185190fcd5b20686c30e7aba034313616d177dae7b54c85a94f8431"
ids=[f"{i:04d}" for i in range(801,841)]
assert manifest["image_ids"]==new_manifest["image_ids"]==ids
folds=result["folds"]
assert len(folds)==5 and all(len(f)==8 for f in folds) and sorted(i for f in folds for i in f)==ids
kx=torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]],dtype=torch.float32).view(1,1,3,3)/8
ky=kx.transpose(-1,-2)
for index,image_id in enumerate(ids,1):
    data=torch.load(Path(manifest["cache_folder"])/f"{image_id}.pt",map_location="cpu",weights_only=True)
    cached=torch.load(Path(new_manifest["cache_folder"])/f"{image_id}.pt",map_location="cpu",weights_only=True)
    assert data["image_id"]==cached["image_id"]==image_id and data["provenance"]==manifest["provenance"]
    assert cached["provenance"]=={"srcnn_sha256":new_manifest["srcnn_sha256"],"source_provenance":data["provenance"],
        "input_sha256":data["input_sha256"],"pytorch_version":new_manifest["pytorch_version"],"fp32":True,"tf32":False}
    padded=F.pad(data["lr_y"].float(),(1,1,1,1),mode="reflect")
    gradient=torch.sqrt(F.conv2d(padded,kx).square()+F.conv2d(padded,ky).square())[0,0]
    a,b,t=cached["srcnn_y"][0,0].double(),data["carn_y"][0,0].double(),data["hr_y"][0,0].double()
    for key in ("6","96"):
        m=result["masks"][key]
        fit=next(f for f in m["folds"] if image_id in f["held_out_ids"])
        rule=fit["rule"]
        composite=b.clone()
        lh,lw=gradient.shape
        for y in range(0,lh,32):
            for x in range(0,lw,32):
                y1,x1=min(y+32,lh),min(x+32,lw)
                if rule["type"]=="global":
                    alpha=rule["alpha_srcnn"]
                else:
                    low=gradient[y:y1,x:x1].mean().item()<=rule["threshold"]
                    alpha=rule["low_alpha_srcnn"] if low else rule["high_alpha_srcnn"]
                r=(slice(y*4,y1*4),slice(x*4,x1*4))
                composite[r]=alpha*a[r]+(1-alpha)*b[r]
        border=int(key)
        err=composite[border:-border,border:-border]-t[border:-border,border:-border]
        psnr=-10*math.log10(err.square().mean().item())
        expected=next(row["spatial_oof_psnr"] for row in m["images"] if row["image_id"]==image_id)
        assert math.isclose(psnr,expected,abs_tol=1e-8),f"{image_id} border{key}: OOF 합성 불일치"
    print(f"Direct OOF composite checks: {index}/40",flush=True)
indices=np.random.default_rng(20261123).integers(0,40,size=(10000,40))
report={"provenance":result["provenance"],"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
    "checks":"all40 direct OOF composites match quadratic SSE scores under both masks",
    "statistics_scope":"exploratory conditional bootstrap of fixed OOF image differences; not independent test CI and does not refit folds per resample",
    "bootstrap_repeats":10000,"seed":20261123,"masks":{},"final_images_read":False}
for key in ("6","96"):
    rows=result["masks"][key]["images"]
    assert [r["image_id"] for r in rows]==ids
    comparisons={}
    for label,field in (("spatial_minus_carn","gain_vs_carn_db"),("spatial_minus_global","gain_vs_global_db")):
        d=np.array([r[field] for r in rows])
        ci=np.quantile(d[indices].mean(axis=1),[.025,.975])
        order=sorted(range(40),key=lambda j:(-d[j],ids[j]))
        comparisons[label]={"mean_db":float(d.mean()),"median_db":float(np.median(d)),"ci95_db":ci.tolist(),
            "improved":int(np.sum(d>1e-10)),"worsened":int(np.sum(d < -1e-10)),"tied":int(np.sum(np.abs(d)<=1e-10)),
            "top2_excluded_ids":[ids[j] for j in order[:2]],"top2_excluded_mean_db":float(d[order[2:]].mean())}
    report["masks"][key]=comparisons
OUT=DEST/"figures";OUT.mkdir(parents=True,exist_ok=True)
fig,axes=plt.subplots(2,1,figsize=(12,6),layout="constrained",sharex=True)
for ax,key in zip(axes,("6","96")):
    rows=result["masks"][key]["images"]
    x=np.arange(40)
    ax.bar(x-.2,[r["gain_vs_carn_db"] for r in rows],width=.4,label="Spatial minus CARN",color="#2b8c89")
    ax.bar(x+.2,[r["gain_vs_global_db"] for r in rows],width=.4,label="Spatial minus global blend OOF",color="#cf7058")
    ax.axhline(0,color="black",linewidth=.8);ax.set_ylabel("Delta PSNR (dB)")
    ax.set_title(f"HR border {key}");ax.legend(fontsize=8)
axes[-1].set_xticks(range(40),ids,rotation=90,fontsize=8)
fig.suptitle("Spatial blend: exploratory development40, image-wise 5-fold OOF")
p1=OUT/"development40_spatial_blend_gains.png"
fig.savefig(p1,dpi=230);fig.savefig(p1.with_suffix(".pdf"));plt.show()
fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
for ax,key in zip(axes,("6","96")):
    m=result["masks"][key]
    spatial=m["oof_mean_psnr"]
    global_mean=math.fsum(r["global_oof_psnr"] for r in m["images"])/40
    carn=spatial-m["gain_vs_carn_db"]
    vals=[0,global_mean-carn,spatial-carn,oracle["masks"][key]["gain_vs_carn_db"]]
    bars=ax.bar(["CARN","Global OOF","Spatial OOF","Spatial oracle*"],vals,color=["#777777","#4682b4","#2b8c89","#cf7058"])
    ax.bar_label(bars,labels=[f"{v:+.6f}" for v in vals],padding=4,fontsize=9)
    ax.set_ylim(min(-.003,min(vals)-.003),max(vals)+.008)
    ax.axhline(0,color="black",linewidth=.8);ax.set_ylabel("Mean gain vs CARN (dB)");ax.set_title(f"HR border {key}")
    ax.tick_params(axis="x",labelrotation=15)
fig.suptitle("Exploratory development40: achievable rule vs HR-informed bound\n*Oracle uses HR; OOF estimates follow earlier development inspection",fontsize=11)
p2=OUT/"development40_spatial_blend_comparison.png"
fig.savefig(p2,dpi=230);fig.savefig(p2.with_suffix(".pdf"));plt.show()
path=DEST/"completion_report.json"
path.write_text(json.dumps(report,indent=2),encoding="utf-8")
files=[source,path,DEST/"oracle_lr32/summary.json",p1,p1.with_suffix(".pdf"),p2,p2.with_suffix(".pdf")]
export=ROOT/"exports/SRCNN_CARN_spatial_blend_evidence_2026-11-23.zip"
export.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(export,"w",compression=zipfile.ZIP_DEFLATED) as z:
    for p in files:z.write(p,p.relative_to(ROOT))
    z.writestr("manifest.json",json.dumps({"files":[{"path":str(p.relative_to(ROOT)),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]},indent=2))
with zipfile.ZipFile(export) as z:assert z.testzip() is None
print("ALL DIRECT COMPOSITE CHECKS: PASSED (40 images x 2 masks)")
for key,comparisons in report["masks"].items():
    print(f"HR border {key}: exploratory OOF statistics")
    for name,r in comparisons.items():
        lo,hi=r["ci95_db"]
        print(f"  {name}: mean={r['mean_db']:+.6f}, CI=[{lo:+.6f}, {hi:+.6f}] dB; improved/worsened/tied={r['improved']}/{r['worsened']}/{r['tied']}")
print(f"Report: {path}")
print(f"Figure 1: {p1}")
print(f"Figure 2: {p2}")
print(f"ZIP: {export}")
print("Final images read: False")
from google.colab import files
files.download(str(export))
