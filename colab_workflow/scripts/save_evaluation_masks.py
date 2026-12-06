"""개발 전 경계 진단을 근거로 주평가·보조 민감도 마스크를 기록한다."""

from pathlib import Path
import json

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
diagnostics = []
for image_id in ("0001", "0002"):
    source = ROOT / f"outputs/diagnostics/{image_id}_carn_crop_boundary.json"
    report = json.loads(source.read_text())
    for margin in (96, 128):
        row = next(row for row in report["rows"] if row["excluded_hr_margin"] == margin)
        diagnostics.append({"image_id": image_id, "excluded_hr_margin": margin,
            "eval_y_max_abs": row["eval_y_max_abs"], "eval_y_rmse": row["eval_y_rmse"]})
config = {
    "primary_border_hr": 6,
    "sensitivity_border_hr": 96,
    "mask_definition": "exclude the given number of HR pixels from all four outer edges",
    "patch_size_lr": 32,
    "patch_grid_origin_lr": [0, 0],
    "include_remainder_patches": True,
    "data_range": 1,
    "sse_dtype": "float64",
    "inference_dtype": "float32",
    "rounding": "none",
    "diagnostic_ids": ["0001", "0002"],
    "reason": "crop comparison differences reached a similar numerical scale at HR margins 96 and 128 on both diagnostic images",
    "diagnostic_observations": diagnostics,
    "scope": "supplementary boundary sensitivity; not proof that all CARN boundary effects vanish",
    "oracle_policy": "recompute patch SSE and oracle separately for each mask; evaluate all methods on the same mask",
}
path = ROOT / "configs/evaluation_masks.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(config, indent=2), encoding="utf-8")
print("Primary border (HR pixels): 6")
print("Sensitivity border (HR pixels): 96")
print("Patch grid: LR 32x32, origin (0, 0), remainder included")
print(f"Saved: {path}")
