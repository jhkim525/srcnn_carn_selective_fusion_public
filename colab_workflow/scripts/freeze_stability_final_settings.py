"""개발 결과로 최종 평가 설정을 고정한다. 최종 이미지는 읽지 않는다."""
from pathlib import Path
import hashlib
import json
ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
RUN = "stability_epoch7_lr1e4_v1"
BASE = ROOT / f"outputs/development/{RUN}"
EXPECTED = "2db99d179185190fcd5b20686c30e7aba034313616d177dae7b54c85a94f8431"
def read(path):
    return json.loads(path.read_text())
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
sources = {"oracle":BASE/"oracle_lr32/summary.json", "blend":BASE/"fixed_blend/summary.json",
    "sobel":BASE/"sobel_5fold_summary.json", "folds":ROOT/"configs/development_folds.json"}
files = {k:read(p) for k,p in sources.items()}
provenance = files["oracle"]["provenance"]
assert provenance["srcnn_sha256"] == EXPECTED
assert files["blend"]["provenance"] == files["sobel"]["provenance"] == provenance
folds = files["folds"]["folds"]
assert files["sobel"]["folds"] == folds
assert len(folds)==5 and all(len(f)==8 for f in folds)
assert sorted(i for f in folds for i in f)==[f"{i:04d}" for i in range(801,841)]
srcnn = ROOT/f"checkpoints/{RUN}/best.pt"
carn = ROOT/"external/CARN-pytorch/checkpoint/carn.pth"
assert digest(srcnn)==EXPECTED
assert digest(carn)==provenance["carn_sha256"]=="85a9dd798c164f7fc1d2c303de3b5780dbb732097144f9560f1ccb5105f67cbc"
masks = {}
for border in (6,96):
    key = str(border)
    blend = files["blend"]["masks"][key]
    sobel = files["sobel"]["masks"][key]
    assert [f["held_out_ids"] for f in blend["fold_results"]]==folds
    assert abs(blend["full_fit_alpha"]-0.03)<1e-12
    for method in ("image","patch"):
        assert sobel[method]["full_fit_rule"]=={"type":"constant","model":"carn"}
    masks[key] = {"border_hr":border, "blend_alpha_srcnn":blend["full_fit_alpha"],
        "image_rule":sobel["image"]["full_fit_rule"], "patch_rule":sobel["patch"]["full_fit_rule"],
        "strong_single":files["oracle"]["masks"][key]["strong_single"]}
config = {"schema_version":1,"run":RUN,"development_ids":[f"{i:04d}" for i in range(801,841)],
    "final_ids":[f"{i:04d}" for i in range(841,901)],"folds":folds,
    "models":{"srcnn":{"path":str(srcnn),"sha256":EXPECTED,"architecture":"Y 9-1-5 64/32; layer padding4/0/2"},
        "carn":{"path":str(carn),"sha256":digest(carn),"multi_scale":True,"group":1,"scale":4,
            "code_commit":"40d3514f81cccd680d846cd5ab07af35f2c8e0e2"}},
    "evaluation":{"scale":4,"primary_border_hr":6,"sensitivity_border_hr":96,
        "patch_lr":32,"grid_origin_lr":[0,0],"remainder":"include","empty_patch":"exclude",
        "inference":"FP32; autocast disabled; TF32 disabled","sse":"FP64","data_range":1,
        "y_formula":"(16+65.481*R+128.553*G+24.966*B)/255; RGB in [0,1]",
        "carn_rgb_clip":[0,1],"prediction_y_clip":[16/255,235/255],"rounding":False,
        "bicubic":{"align_corners":False,"antialias":False},"aggregation":"image-equal mean PSNR",
        "blend_arithmetic":"FP64 blend of clipped FP32 predictions"},
    "feature_definition":files["sobel"]["feature_definition"],"masks":masks,
    "comparisons":["bicubic","srcnn","carn","equal_blend","fixed_blend","image_rule","patch_rule"],
    "diagnostics":["image_oracle","patch_oracle"],
    "statistics":{"paired_bootstrap_repeats":10000,"confidence":0.95,"seed":20261123,
        "resampling_unit":"image","method":"percentile","tie_tolerance_db":1e-10},
    "source_files":{k:{"path":str(p),"sha256":digest(p)} for k,p in sources.items()},
    "limitations":["CARN per-image training/checkpoint-selection history not fully verified",
        "development inspected repeatedly; final images must not be used for retuning"],
    "status":"settings_frozen_before_final_evaluation; evaluator edge-case checks still required"}
path = ROOT/"configs/final_evaluation_stability_v1.json"
encoded = json.dumps(config,ensure_ascii=False,indent=2)+"\n"
if path.exists():
    if read(path)!=config:
        raise RuntimeError("기존 동결 설정과 다릅니다. 덮어쓰지 않습니다.")
else:
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(encoded,encoding="utf-8")
    temp.replace(path)
print("Frozen settings: OK")
print("Final IDs: 0841-0900 (60 images; not read)")
print("Borders: primary=6, sensitivity=96; LR patch=32")
print("Blend alpha (SRCNN): 0.03 for both masks")
print("Image / patch rule: constant CARN for both masks")
print(f"Config: {path}")
print(f"SHA-256: {digest(path)}")
