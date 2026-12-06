"""저장 SSE·오차 교차합으로 고정 가중평균의 5-fold 개발 성능을 계산한다."""

from pathlib import Path
import json
import math
import numpy as np
import torch

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
RUN = "stability_epoch7_lr1e4_v1"
BASE = ROOT / f"outputs/development/{RUN}"
oracle = json.loads((BASE / "oracle_lr32/summary.json").read_text())
manifest = json.loads((ROOT / "outputs/development/cache_manifest.json").read_text())
new_manifest = json.loads((BASE / "cache_manifest.json").read_text())
EXPECTED = "2db99d179185190fcd5b20686c30e7aba034313616d177dae7b54c85a94f8431"
assert oracle["provenance"] == {**manifest["provenance"], "srcnn_sha256": EXPECTED}
assert new_manifest["srcnn_sha256"] == EXPECTED
assert new_manifest["source_provenance"] == manifest["provenance"]
ids = [f"{i:04d}" for i in range(801, 841)]
assert manifest["image_ids"] == new_manifest["image_ids"] == ids
fold_path = ROOT / "configs/development_folds.json"
if fold_path.exists():
    folds = json.loads(fold_path.read_text())["folds"]
else:
    shuffled = np.random.default_rng(42).permutation(ids).tolist()
    folds = [shuffled[i*8:(i+1)*8] for i in range(5)]
flat = [i for fold in folds for i in fold]
if len(folds) != 5 or any(len(fold) != 8 for fold in folds) or sorted(flat) != ids:
    raise RuntimeError("5-fold 이미지 분할이 올바르지 않습니다.")
if not fold_path.exists():
    fold_path.parent.mkdir(parents=True, exist_ok=True)
    fold_path.write_text(json.dumps({"seed": 42, "generator": "numpy.default_rng",
        "folds": folds}, indent=2), encoding="utf-8")
alphas = np.arange(101, dtype=np.float64)/100
summaries = {}
for border in (6, 96):
    score_rows = []
    for image_id in ids:
        path = BASE / f"oracle_lr32/border_{border:03d}/{image_id}.json"
        row = json.loads(path.read_text())
        if row["image_id"] != image_id or row["border_hr"] != border:
            raise RuntimeError("오차 기록의 이미지·마스크가 다릅니다.")
        sa, sb = row["single_sse"]["srcnn"], row["single_sse"]["carn"]
        cross = math.fsum(p["error_cross_sum"] for p in row["patches"])
        sse = alphas**2*sa + (1-alphas)**2*sb + 2*alphas*(1-alphas)*cross
        if not np.isfinite(sse).all() or np.any(sse <= 0):
            raise RuntimeError("가중평균 SSE 계산을 확인하세요.")
        scores = -10*np.log10(sse/row["valid_pixels"])
        assert math.isclose(float(scores[0]), row["carn_psnr"], abs_tol=1e-8)
        assert math.isclose(float(scores[100]), row["srcnn_psnr"], abs_tol=1e-8)
        # Verify the quadratic formula against direct FP64 image blending.
        data = torch.load(Path(manifest["cache_folder"])/f"{image_id}.pt", map_location="cpu", weights_only=True)
        cached = torch.load(Path(new_manifest["cache_folder"])/f"{image_id}.pt", map_location="cpu", weights_only=True)
        assert data["image_id"] == cached["image_id"] == image_id
        assert data["provenance"] == manifest["provenance"]
        assert cached["provenance"] == {"srcnn_sha256": EXPECTED,
            "source_provenance": data["provenance"], "input_sha256": data["input_sha256"],
            "pytorch_version": new_manifest["pytorch_version"], "fp32": True, "tf32": False}
        a = cached["srcnn_y"][...,border:-border,border:-border].double()
        b = data["carn_y"][...,border:-border,border:-border].double()
        target = data["hr_y"][...,border:-border,border:-border].double()
        assert a.shape == b.shape == target.shape and target.numel() == row["valid_pixels"]
        for ai in (0,3,50,100):
            alpha = float(alphas[ai])
            direct = (alpha*a+(1-alpha)*b-target).square().sum().item()
            assert math.isclose(direct, float(sse[ai]), rel_tol=1e-10, abs_tol=1e-8)
        del data,cached,a,b,target
        score_rows.append(scores)
    matrix = np.stack(score_rows)
    means = matrix.mean(axis=0)
    best_index = int(np.argmax(means))
    oof = np.empty(40, dtype=np.float64)
    fold_results = []
    for fold_id, held_ids in enumerate(folds):
        test = np.array([i in held_ids for i in ids])
        chosen = int(np.argmax(matrix[~test].mean(axis=0)))
        oof[test] = matrix[test, chosen]
        fold_results.append({"fold": fold_id, "held_out_ids": held_ids,
            "alpha": float(alphas[chosen]),
            "held_out_mean_psnr": float(matrix[test, chosen].mean())})
    strong = oracle["masks"][str(border)]["strong_single"]
    baseline = matrix[:, 0 if strong == "carn" else 100]
    oof_mean = float(oof.mean())
    summaries[str(border)] = {"strong_single": strong,
        "baseline_mean_psnr": float(baseline.mean()),
        "alpha_grid": alphas.tolist(), "full_development_mean_psnr_grid": means.tolist(),
        "full_fit_alpha": float(alphas[best_index]),
        "full_fit_mean_psnr": float(means[best_index]),
        "full_fit_gain_db": float(means[best_index]-baseline.mean()),
        "equal_blend_mean_psnr": float(means[50]),
        "oof_mean_psnr": oof_mean, "oof_gain_db": float((oof-baseline).mean()),
        "oof_improved_images": int(np.sum(oof > baseline)), "fold_results": fold_results,
        "images": [{"image_id": image_id, "oof_psnr": float(oof[i]),
                    "delta_vs_strong_db": float(oof[i]-baseline[i])} for i,image_id in enumerate(ids)]}
    print(f"HR border {border}: baseline={strong}, mean={baseline.mean():.6f} dB")
    print(f"  50:50 blend mean={means[50]:.6f} dB")
    print(f"  Full-development fit: alpha={alphas[best_index]:.2f}, mean={means[best_index]:.6f}, gain={means[best_index]-baseline.mean():+.6f} dB")
    print(f"  5-fold held-out mean={oof_mean:.6f}, gain={(oof-baseline).mean():+.6f} dB, improved={np.sum(oof>baseline)}/40")
path = BASE / "fixed_blend/summary.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps({"formula": "alpha*Y_SRCNN+(1-alpha)*Y_CARN",
    "provenance": oracle["provenance"], "fold_file": str(fold_path),
    "direct_sse_checks": "every image and mask at alpha 0,0.03,0.50,1; FP64 blending",
    "tie_break": "smaller_alpha_first", "masks": summaries,
    "scope": "development diagnostic; full fit is not held-out or final evaluation"}, indent=2), encoding="utf-8")
print(f"Folds: {fold_path}")
print(f"Saved: {path}")
