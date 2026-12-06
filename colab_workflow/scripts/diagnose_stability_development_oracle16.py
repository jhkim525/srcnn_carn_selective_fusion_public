"""같은 개발 캐시에서 LR16 격자의 선택 이득을 LR32와 비교한다."""

from pathlib import Path
import json
import math
import torch

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
manifest = json.loads((ROOT / "outputs/development/cache_manifest.json").read_text())
RUN = "stability_epoch7_lr1e4_v1"
new_manifest = json.loads((ROOT / f"outputs/development/{RUN}/cache_manifest.json").read_text())
reference = json.loads((ROOT / f"outputs/development/{RUN}/oracle_lr32/summary.json").read_text())
ids = [f"{i:04d}" for i in range(801,841)]
EXPECTED = "2db99d179185190fcd5b20686c30e7aba034313616d177dae7b54c85a94f8431"
provenance = {**manifest["provenance"], "srcnn_sha256": EXPECTED}
assert manifest["image_ids"] == new_manifest["image_ids"] == ids
assert new_manifest["srcnn_sha256"] == EXPECTED
assert new_manifest["source_provenance"] == manifest["provenance"]
assert reference["provenance"] == provenance
PATCH = 16
DEST = ROOT / f"outputs/development/{RUN}/oracle_lr16"
rows_by_border = {6: [], 96: []}

def psnr(sse, count):
    return -10*math.log10(sse/count) if sse > 0 else float("inf")

for index, image_id in enumerate(ids, 1):
    data = torch.load(Path(manifest["cache_folder"])/f"{image_id}.pt", map_location="cpu", weights_only=True)
    if data["image_id"] != image_id or data["provenance"] != manifest["provenance"]:
        raise RuntimeError(f"{image_id}: 캐시 출처 불일치")
    cached = torch.load(Path(new_manifest["cache_folder"])/f"{image_id}.pt", map_location="cpu", weights_only=True)
    assert cached["image_id"] == image_id
    assert cached["provenance"] == {"srcnn_sha256": EXPECTED,
        "source_provenance": data["provenance"], "input_sha256": data["input_sha256"],
        "pytorch_version": new_manifest["pytorch_version"], "fp32": True, "tf32": False}
    truth = data["hr_y"][0, 0].double()
    ea = cached["srcnn_y"][0, 0].double()-truth
    eb = data["carn_y"][0, 0].double()-truth
    lh, lw = data["lr_y"].shape[-2:]
    assert truth.shape == ea.shape == eb.shape == (lh*4, lw*4)
    assert torch.isfinite(ea).all().item() and torch.isfinite(eb).all().item()
    for border in (6, 96):
        mask = torch.zeros_like(truth, dtype=torch.bool)
        mask[border:-border, border:-border] = True
        count = int(mask.sum().item())
        sa, sb = ea[mask].square().sum().item(), eb[mask].square().sum().item()
        patches = []
        for y in range(0, lh, PATCH):
            for x in range(0, lw, PATCH):
                y1, x1 = min(y+PATCH, lh), min(x+PATCH, lw)
                region = (slice(y*4, y1*4), slice(x*4, x1*4))
                valid = mask[region]
                n = int(valid.sum().item())
                if n == 0:
                    continue
                pa = ea[region][valid].square().sum().item()
                pb = eb[region][valid].square().sum().item()
                patches.append({"lr_box": [y,x,y1,x1], "valid_pixels": n,
                                "srcnn_sse": pa, "carn_sse": pb})
        assert sum(p["valid_pixels"] for p in patches) == count
        for name, total in (("srcnn", sa), ("carn", sb)):
            assert math.isclose(math.fsum(p[f"{name}_sse"] for p in patches), total, rel_tol=1e-10, abs_tol=1e-8)
        oracle = math.fsum(min(p["srcnn_sse"], p["carn_sse"]) for p in patches)
        previous = next(r for r in reference["masks"][str(border)]["images"] if r["image_id"] == image_id)
        composite_error = eb.clone()
        for p in patches:
            if p["srcnn_sse"] < p["carn_sse"]:
                y0,x0,y1,x1 = p["lr_box"]
                composite_error[y0*4:y1*4,x0*4:x1*4] = ea[y0*4:y1*4,x0*4:x1*4]
        assert math.isclose(composite_error[mask].square().sum().item(), oracle, rel_tol=1e-10, abs_tol=1e-8)
        del composite_error
        assert math.isclose(psnr(sa,count), previous["srcnn_psnr"], abs_tol=1e-8)
        score = psnr(oracle, count)
        assert score + 1e-8 >= previous["patch_oracle_psnr"]
        assert math.isclose(psnr(sb, count), previous["carn_psnr"], abs_tol=1e-8)
        row = {"image_id": image_id, "valid_pixels": count, "srcnn_psnr": psnr(sa,count),
               "carn_psnr": psnr(sb,count), "patch_oracle_psnr": score}
        rows_by_border[border].append(row)
        folder = DEST / f"border_{border:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder/f"{image_id}.json").write_text(json.dumps({**row, "patches": patches}, indent=2), encoding="utf-8")
    print(f"LR16 diagnostic: {index}/40 {image_id}", flush=True)

summaries = {}
for border, rows in rows_by_border.items():
    base = reference["masks"][str(border)]
    strong = base["strong_single"]
    mean = math.fsum(r["patch_oracle_psnr"] for r in rows)/40
    for row in rows:
        row["gain_vs_strong_db"] = row["patch_oracle_psnr"]-row[f"{strong}_psnr"]
    ordered = sorted(rows, key=lambda r: (-r["gain_vs_strong_db"],r["image_id"]))
    gain = mean-base["mean_psnr_db"][strong]
    extra = mean-base["mean_psnr_db"]["patch_oracle"]
    trimmed = math.fsum(r["gain_vs_strong_db"] for r in ordered[2:])/38
    summaries[str(border)] = {"strong_single": strong, "mean_patch_oracle_psnr": mean,
        "gain_vs_strong_db": gain, "gain_vs_lr32_db": extra,
        "top2_excluded_mean_gain_db": trimmed,
        "top2_excluded_ids": [r["image_id"] for r in ordered[:2]], "images": rows}
    print(f"HR border {border}: LR16 mean oracle={mean:.6f} dB")
    print(f"  Gain vs {strong}: {gain:+.6f} dB; gain vs LR32 oracle: {extra:+.6f} dB")
    print(f"  Top-2 excluded mean gain: {trimmed:+.6f} dB")
path = DEST / "summary.json"
path.write_text(json.dumps({"patch_lr": PATCH, "provenance": provenance,
    "masks": summaries, "purpose": "diagnostic_only_primary_lr32_design_unchanged"}, indent=2), encoding="utf-8")
print(f"Saved: {path}")
