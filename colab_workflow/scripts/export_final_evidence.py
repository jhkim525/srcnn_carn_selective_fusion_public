"""최종 논문 근거 JSON·그림을 ZIP으로 내보낸다. 대용량 출력 텐서는 제외한다."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
BASE = ROOT/"outputs/final_stability_v1"
RUN = "stability_epoch7_lr1e4_v1"
def read(p):
    return json.loads(p.read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
config_path = ROOT/"configs/final_evaluation_stability_v1.json"
assert sha(config_path)=="73febdb2f593cc10f20e4bfdbbd27b72ad4f1b23a4164602f44ab22b112f0754"
summary_path = BASE/"summary.json"
summary = read(summary_path)
assert summary["image_ids"]==[f"{i:04d}" for i in range(841,901)]
assert read(BASE/"paired_statistics.json")["summary_sha256"]==sha(summary_path)
assert read(BASE/"figures/final_diagnostics.json")["summary_sha256"]==sha(summary_path)
paths = [config_path,ROOT/"data/final_split_stability_v1.json",ROOT/"configs/development_folds.json"]
paths += [BASE/n for n in ("summary.json","paired_statistics.json","boundary_cost_analysis.json",
    "benchmark_0801.json","evaluator_checks.json","run_environment.json")]
paths += list((BASE/"figures").glob("*.json")) + list((BASE/"figures").glob("*.png")) + list((BASE/"figures").glob("*.pdf"))
for border in (6,96):
    paths += [BASE/f"border_{border:03d}/{i:04d}.json" for i in range(841,901)]
DEV = ROOT/f"outputs/development/{RUN}"
paths += [DEV/n for n in ("cache_manifest.json","oracle_lr32/summary.json","oracle_lr16/summary.json",
    "pixel_oracle/summary.json","fixed_blend/summary.json","sobel_5fold_summary.json")]
paths += [ROOT/f"outputs/{RUN}/{n}" for n in ("summary.json","training_validation_curves.png","training_validation_curves.pdf")]
# Required publication figures must be present, even if glob returned other files.
for name in ("final60_mean_psnr","final60_gains_ci","0841_boundary_profile","0843_oracle_opportunity","0843_oracle_context_contrast"):
    for suffix in ("png","pdf"):
        assert (BASE/f"figures/{name}.{suffix}").is_file(), f"그림 누락: {name}.{suffix}"
paths = sorted(set(paths))
for p in paths:
    if not p.is_file():
        raise FileNotFoundError(f"근거 파일이 없습니다: {p}")
entries = [{"path":p.relative_to(ROOT).as_posix(),"bytes":p.stat().st_size,"sha256":sha(p)} for p in paths]
manifest = {"config_sha256":sha(config_path),"entries":entries,
    "scope":"analysis evidence and figures only; source data, model weights and output tensors remain on Drive",
    "note":"single-image benchmark; post-hoc opportunity example; contrast stretch is display-only"}
README = """SRCNN–CARN final evidence bundle
Paths are relative to /content/drive/MyDrive/SRCNN_CARN.
Start with outputs/final_stability_v1/summary.json and paired_statistics.json.
Figures are under outputs/final_stability_v1/figures (PNG and PDF).
SHA-256 hashes and file sizes are listed in evidence_manifest.json.
Large dataset archives, checkpoints and output tensors are retained on Drive and excluded here.
This package preserves frozen results; do not retune on final images.
"""
EXPORT = ROOT/"exports"
EXPORT.mkdir(exist_ok=True)
path = EXPORT/"SRCNN_CARN_final_evidence_2026-11-23.zip"
temp = path.with_suffix(".zip.tmp")
with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED) as archive:
    for p,entry in zip(paths,entries):
        archive.write(p,entry["path"])
    archive.writestr("evidence_manifest.json",json.dumps(manifest,indent=2))
    archive.writestr("README.txt",README)
with zipfile.ZipFile(temp) as archive:
    assert archive.testzip() is None
    for entry in entries:
        assert hashlib.sha256(archive.read(entry["path"])).hexdigest()==entry["sha256"]
temp.replace(path)
print(f"Evidence files: {len(entries)}")
print("ZIP and SHA-256 checks: OK")
print(f"Size (MiB): {path.stat().st_size/2**20:.2f}")
print(f"Saved: {path}")
print(f"SHA-256: {sha(path)}")
from google.colab import files
files.download(str(path))
