"""두 고정 Y 출력의 픽셀별 선택 상한을 개발 캐시에서 계산한다."""

from pathlib import Path
import json
import math
import torch

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
manifest = json.loads((ROOT / "outputs/development/cache_manifest.json").read_text())
RUN = "stability_epoch7_lr1e4_v1"
new_manifest = json.loads((ROOT / f"outputs/development/{RUN}/cache_manifest.json").read_text())
previous = json.loads((ROOT / f"outputs/development/{RUN}/oracle_lr16/summary.json").read_text())
ids = [f"{i:04d}" for i in range(801,841)]
EXPECTED = "2db99d179185190fcd5b20686c30e7aba034313616d177dae7b54c85a94f8431"
provenance = {**manifest["provenance"], "srcnn_sha256": EXPECTED}
assert manifest["image_ids"] == new_manifest["image_ids"] == ids
assert new_manifest["srcnn_sha256"] == EXPECTED
assert new_manifest["source_provenance"] == manifest["provenance"]
assert previous["provenance"] == provenance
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
    truth = data["hr_y"].double()
    a, b = cached["srcnn_y"].double(), data["carn_y"].double()
    assert a.shape == b.shape == truth.shape
    assert all(torch.isfinite(t).all().item() for t in (truth,a,b))
    for border in (6, 96):
        ea = (a[..., border:-border, border:-border]-truth[..., border:-border, border:-border]).square()
        eb = (b[..., border:-border, border:-border]-truth[..., border:-border, border:-border]).square()
        count = ea.numel()
        sa, sb = ea.sum().item(), eb.sum().item()
        oracle_sse = torch.minimum(ea, eb).sum().item()
        score = psnr(oracle_sse, count)
        before = next(r for r in previous["masks"][str(border)]["images"] if r["image_id"] == image_id)
        assert score + 1e-8 >= before["patch_oracle_psnr"]
        assert math.isclose(psnr(sa,count), before["srcnn_psnr"], abs_tol=1e-8)
        assert math.isclose(psnr(sb,count), before["carn_psnr"], abs_tol=1e-8)
        rows_by_border[border].append({"image_id": image_id, "valid_pixels": count,
            "srcnn_psnr": psnr(sa,count), "carn_psnr": psnr(sb,count),
            "pixel_oracle_psnr": score, "pixel_oracle_sse": oracle_sse,
            "srcnn_strict_win_pixels": int((ea < eb).sum().item()),
            "carn_strict_win_pixels": int((eb < ea).sum().item()),
            "tied_pixels": int((ea == eb).sum().item())})
    print(f"Pixel oracle diagnostic: {index}/40 {image_id}", flush=True)

summaries = {}
for border, rows in rows_by_border.items():
    mean = math.fsum(r["pixel_oracle_psnr"] for r in rows)/40
    strong = previous["masks"][str(border)]["strong_single"]
    single_mean = math.fsum(r[f"{strong}_psnr"] for r in rows)/40
    gain = mean-single_mean
    extra = mean-previous["masks"][str(border)]["mean_patch_oracle_psnr"]
    for r in rows:
        r["gain_vs_strong_db"] = r["pixel_oracle_psnr"]-r[f"{strong}_psnr"]
    ordered = sorted(rows, key=lambda r: (-r["gain_vs_strong_db"],r["image_id"]))
    trimmed = math.fsum(r["gain_vs_strong_db"] for r in ordered[2:])/38
    summaries[str(border)] = {"mean_pixel_oracle_psnr": mean, "strong_single": strong,
        "gain_vs_strong_db": gain, "gain_vs_lr16_db": extra,
        "top2_excluded_mean_gain_db": trimmed,
        "top2_excluded_ids": [r["image_id"] for r in ordered[:2]], "images": rows}
    print(f"HR border {border}: mean pixel oracle={mean:.6f} dB")
    print(f"  Gain vs {strong}: {gain:+.6f} dB; gain vs LR16 oracle: {extra:+.6f} dB")
    print(f"  Top-2 excluded mean gain: {trimmed:+.6f} dB")
path = ROOT / f"outputs/development/{RUN}/pixel_oracle/summary.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps({"provenance": provenance, "masks": summaries,
    "scope": "pixelwise selection of the two fixed Y outputs; not a bound on blending",
    "purpose": "diagnostic_only_primary_lr32_design_unchanged"}, indent=2), encoding="utf-8")
print(f"Saved: {path}")
