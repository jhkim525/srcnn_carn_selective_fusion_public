"""개발 캐시 40장으로 두 마스크의 단독·이미지·LR32 패치 oracle을 비교한다."""

from pathlib import Path
import hashlib
import json
import math
import torch

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
split = json.loads((ROOT / "data/development_split.json").read_text())
manifest = json.loads((ROOT / "outputs/development/cache_manifest.json").read_text())
config = split["evaluation_masks"]
ids = [f"{i:04d}" for i in range(801, 841)]
if split["image_ids"] != ids or manifest["image_ids"] != ids:
    raise RuntimeError("개발 이미지 목록이 계획서와 다릅니다.")
if (config["primary_border_hr"], config["sensitivity_border_hr"], config["patch_size_lr"]) != (6, 96, 32):
    raise RuntimeError("고정 평가 설정과 다릅니다.")
RUN = "stability_epoch7_lr1e4_v1"
EXPECTED = "2db99d179185190fcd5b20686c30e7aba034313616d177dae7b54c85a94f8431"
new_manifest = json.loads((ROOT / f"outputs/development/{RUN}/cache_manifest.json").read_text())
assert new_manifest["image_ids"] == ids
assert new_manifest["srcnn_sha256"] == EXPECTED
assert new_manifest["source_provenance"] == manifest["provenance"]
assert hashlib.sha256((ROOT / f"checkpoints/{RUN}/best.pt").read_bytes()).hexdigest() == EXPECTED
provenance = {**manifest["provenance"], "srcnn_sha256": EXPECTED}
DEST = ROOT / f"outputs/development/{RUN}/oracle_lr32"
PATCH = 32
all_rows = {6: [], 96: []}

def psnr(sse, count):
    return -10*math.log10(sse/count) if sse > 0 else float("inf")

for index, image_id in enumerate(ids, 1):
    data = torch.load(Path(manifest["cache_folder"]) / f"{image_id}.pt", map_location="cpu", weights_only=True)
    if data["image_id"] != image_id or data["provenance"] != manifest["provenance"]:
        raise RuntimeError(f"{image_id}: 캐시 출처가 다릅니다.")
    cached = torch.load(Path(new_manifest["cache_folder"]) / f"{image_id}.pt", map_location="cpu", weights_only=True)
    expected_provenance = {"srcnn_sha256": EXPECTED, "source_provenance": data["provenance"],
        "input_sha256": data["input_sha256"], "pytorch_version": new_manifest["pytorch_version"],
        "fp32": True, "tf32": False}
    assert cached["image_id"] == image_id and cached["provenance"] == expected_provenance
    truth = data["hr_y"][0, 0].double()
    a, b = cached["srcnn_y"][0, 0].double(), data["carn_y"][0, 0].double()
    bicubic = data["bicubic_y"][0, 0].double()
    lh, lw = data["lr_y"].shape[-2:]
    assert truth.shape == a.shape == b.shape == bicubic.shape == (lh*4, lw*4)
    assert all(torch.isfinite(t).all().item() for t in (truth, a, b, bicubic))
    ea, eb = a-truth, b-truth
    for border in (6, 96):
        mask = torch.zeros_like(truth, dtype=torch.bool)
        mask[border:-border, border:-border] = True
        count = int(mask.sum().item())
        assert count > 0
        scores = {"srcnn": ea[mask].square().sum().item(),
                  "carn": eb[mask].square().sum().item(),
                  "bicubic": (bicubic[mask]-truth[mask]).square().sum().item()}
        patches = []
        for y in range(0, lh, PATCH):
            for x in range(0, lw, PATCH):
                y1, x1 = min(y+PATCH, lh), min(x+PATCH, lw)
                region = (slice(y*4, y1*4), slice(x*4, x1*4))
                valid = mask[region]
                n = int(valid.sum().item())
                if n == 0:
                    continue
                da, db = ea[region][valid], eb[region][valid]
                sa, sb = da.square().sum().item(), db.square().sum().item()
                patches.append({"lr_box": [y,x,y1,x1], "valid_pixels": n,
                    "srcnn_sse": sa, "carn_sse": sb,
                    "error_cross_sum": (da*db).sum().item(),
                    "relative_error": (sa-sb)/max(sa+sb, 1e-30)})
        assert sum(p["valid_pixels"] for p in patches) == count
        for name in ("srcnn", "carn"):
            assert math.isclose(math.fsum(p[f"{name}_sse"] for p in patches), scores[name], rel_tol=1e-10, abs_tol=1e-8)
        image_sse = min(scores["srcnn"], scores["carn"])
        oracle_sse = math.fsum(min(p["srcnn_sse"], p["carn_sse"]) for p in patches)
        composite = b.clone()
        for p in patches:
            if p["srcnn_sse"] < p["carn_sse"]:
                y0,x0,y1,x1 = p["lr_box"]
                composite[y0*4:y1*4,x0*4:x1*4] = a[y0*4:y1*4,x0*4:x1*4]
        composite_sse = (composite[mask]-truth[mask]).square().sum().item()
        assert math.isclose(composite_sse, oracle_sse, rel_tol=1e-10, abs_tol=1e-8)
        del composite
        assert oracle_sse <= image_sse + 1e-8
        row = {"image_id": image_id, "valid_pixels": count,
            **{f"{name}_psnr": psnr(sse, count) for name, sse in scores.items()},
            "image_oracle_psnr": psnr(image_sse, count), "patch_oracle_psnr": psnr(oracle_sse, count)}
        all_rows[border].append(row)
        folder = DEST / f"border_{border:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{image_id}.json").write_text(json.dumps({**row, "border_hr": border,
            "single_sse": scores, "image_oracle_sse": image_sse,
            "patch_oracle_sse": oracle_sse, "patches": patches}, indent=2), encoding="utf-8")
    del data, truth, a, b, bicubic, ea, eb, mask
    print(f"Oracle analysis: {index}/40 {image_id}", flush=True)

summaries = {}
for border, rows in all_rows.items():
    keys = ("bicubic", "srcnn", "carn", "image_oracle", "patch_oracle")
    means = {k: math.fsum(r[f"{k}_psnr"] for r in rows)/len(rows) for k in keys}
    strong = max(("srcnn", "carn"), key=lambda k: means[k])
    for r in rows:
        r["patch_gain_vs_strong_db"] = r["patch_oracle_psnr"]-r[f"{strong}_psnr"]
    ordered = sorted(rows, key=lambda r: (-r["patch_gain_vs_strong_db"], r["image_id"]))
    excluded = [r["image_id"] for r in ordered[:2]]
    trimmed = math.fsum(r["patch_gain_vs_strong_db"] for r in ordered[2:])/38
    gain = means["patch_oracle"]-means[strong]
    spatial_gain = means["patch_oracle"]-means["image_oracle"]
    summaries[str(border)] = {"mean_psnr_db": means, "strong_single": strong,
        "patch_gain_vs_strong_db": gain, "patch_gain_vs_image_oracle_db": spatial_gain,
        "top2_excluded_ids": excluded, "top2_excluded_mean_gain_db": trimmed, "images": rows}
    print(f"HR border {border}: strong single={strong}")
    print("Mean PSNR: " + ", ".join(f"{k}={v:.6f}" for k,v in means.items()) + " dB")
    print(f"Patch oracle minus strong single: {gain:+.6f} dB")
    print(f"Patch oracle minus image oracle: {spatial_gain:+.6f} dB")
    print(f"Top-2 excluded mean gain: {trimmed:+.6f} dB, excluded={excluded}")

main = summaries["6"]
gain = main["patch_gain_vs_strong_db"]
if gain < 0.05:
    decision = "below_0.05_check_training_evaluation_then_stop_rule_expansion_and_diagnose_lr16"
elif gain < 0.10:
    decision = "0.05_to_0.10_brief_sobel_only"
elif main["top2_excluded_mean_gain_db"] < 0.05 or main["patch_gain_vs_image_oracle_db"] < 0.01:
    decision = "at_least_0.10_but_concentrated_or_small_spatial_gain_one_sobel_diagnostic"
else:
    decision = "proceed_to_rule_development"
path = DEST / "summary.json"
path.write_text(json.dumps({"patch_lr": PATCH, "provenance": provenance,
    "relative_error_definition": "(srcnn_sse-carn_sse)/(srcnn_sse+carn_sse), positive favors CARN",
    "masks": summaries, "primary_plan_decision": decision}, indent=2), encoding="utf-8")
print(f"Primary plan decision: {decision}")
print(f"Saved: {path}")
