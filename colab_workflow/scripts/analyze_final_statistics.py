"""고정된 최종60장의 대응 차이를 이미지 단위 bootstrap으로 집계한다."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
BASE = ROOT/"outputs/final_stability_v1"
cp = ROOT/"configs/final_evaluation_stability_v1.json"
config_sha = hashlib.sha256(cp.read_bytes()).hexdigest()
assert config_sha=="73febdb2f593cc10f20e4bfdbbd27b72ad4f1b23a4164602f44ab22b112f0754"
config = json.loads(cp.read_text())
source = BASE/"summary.json"
summary = json.loads(source.read_text())
assert summary["provenance"]["config_sha256"]==config_sha
ids = [f"{i:04d}" for i in range(841,901)]
assert summary["image_ids"]==config["final_ids"]==ids
policy = config["statistics"]
assert policy["paired_bootstrap_repeats"]==10000 and policy["confidence"]==0.95
rng = np.random.default_rng(policy["seed"])
# Each draw samples image IDs once; all methods and masks use the same draws.
indices = rng.integers(0,60,size=(10000,60))
tol = policy["tie_tolerance_db"]
pairs = [("srcnn","bicubic"),("carn","bicubic"),("srcnn","carn"),
    ("equal_blend","carn"),("fixed_blend","carn"),("image_rule","carn"),
    ("patch_rule","carn"),("patch_rule","fixed_blend"),("patch_rule","image_rule"),
    ("image_oracle","carn"),("patch_oracle","carn"),("patch_oracle","image_oracle")]
def describe(delta):
    if not np.isfinite(delta).all():
        raise ValueError("점수에 유한하지 않은 값이 있습니다.")
    boot = delta[indices].mean(axis=1)
    lo,hi = np.quantile(boot,[0.025,0.975])
    order = sorted(range(60),key=lambda j:(-float(delta[j]),ids[j]))
    return {"mean_delta_db":float(delta.mean()),"median_delta_db":float(np.median(delta)),
        "ci95_percentile_db":[float(lo),float(hi)],
        "improved":int(np.sum(delta>tol)),"worsened":int(np.sum(delta < -tol)),
        "tied":int(np.sum(np.abs(delta)<=tol)),
        "top2_excluded_ids":[ids[j] for j in order[:2]],
        "top2_excluded_mean_delta_db":float(delta[order[2:]].mean()),
        "images":[{"image_id":i,"delta_db":float(delta[j])} for j,i in enumerate(ids)]}
# Analytical sanity checks of pairing and degenerate confidence intervals.
assert describe(np.zeros(60))["ci95_percentile_db"]==[0.0,0.0]
constant = describe(np.ones(60)*0.125)
assert constant["ci95_percentile_db"]==[0.125,0.125]
report = {"config_sha256":config_sha,"summary_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
    "statistics":policy,"bootstrap_generator":"numpy.default_rng; same image draws for all comparisons",
    "numpy_version":np.__version__,"image_ids":ids,"masks":{},
    "scope":"pointwise descriptive CIs; no multiplicity correction; no model retuning"}
for key in ("6","96"):
    rows = summary["masks"][key]["images"]
    assert [r["image_id"] for r in rows]==ids
    scores = {name:np.array([r["psnr_db"][name] for r in rows],dtype=np.float64) for name in rows[0]["psnr_db"]}
    for name,values in scores.items():
        assert np.isfinite(values).all()
        assert math.isclose(float(values.mean()),summary["masks"][key]["mean_psnr_db"][name],abs_tol=1e-10)
    assert np.array_equal(scores["patch_rule"],scores["carn"])
    assert np.array_equal(scores["image_rule"],scores["carn"])
    comparisons = {}
    print(f"HR border {key}: paired bootstrap (10000 resamples)")
    for method,baseline in pairs:
        name = f"{method}_minus_{baseline}"
        result = describe(scores[method]-scores[baseline])
        comparisons[name] = result
        lo,hi = result["ci95_percentile_db"]
        print(f"  {name}: mean={result['mean_delta_db']:+.6f}, median={result['median_delta_db']:+.6f}, 95% CI=[{lo:+.6f}, {hi:+.6f}] dB")
        print(f"    improved/worsened/tied={result['improved']}/{result['worsened']}/{result['tied']}; top2-excluded={result['top2_excluded_mean_delta_db']:+.6f} dB")
    report["masks"][key] = {"comparisons":comparisons}
path = BASE/"paired_statistics.json"
temp = path.with_suffix(".json.tmp")
temp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
temp.replace(path)
print("Statistical checks: OK")
print(f"Saved: {path}")
