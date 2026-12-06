"""1–8 epoch 검증의 최고 모델을 기존 개발 모델과 분리해 보관한다."""

from pathlib import Path
import hashlib
import json
import shutil
import torch

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
report_path = ROOT / "outputs/full/validation_epochs_1_to_8.json"
report = json.loads(report_path.read_text())
ids = [f"{i:04d}" for i in range(781, 801)]
if report["selection_ids"] != ids or report["border_hr"] != 6 or report["data_range"] != 1:
    raise RuntimeError("검증 이미지 또는 평가 설정이 다릅니다.")
candidates = sorted(report["candidates"], key=lambda item: item["epoch"])
if [item["epoch"] for item in candidates] != list(range(1, 9)):
    raise RuntimeError("1–8 epoch 검증 후보를 확인하세요.")
best = max(candidates, key=lambda item: item["mean_psnr_db"])
source = Path(best["checkpoint"])
digest = hashlib.sha256(source.read_bytes()).hexdigest()
if digest != best["sha256"]:
    raise RuntimeError("검증 이후 후보 가중치가 달라졌습니다.")
state = torch.load(source, map_location="cpu", weights_only=True)
if state["full_epoch"] != best["epoch"] or state["cursor"] != 780 or set(ids) & set(state["training_ids"]):
    raise RuntimeError("체크포인트 완료 상태 또는 학습 구간을 확인하세요.")
destination = ROOT / f"checkpoints/full/selected_epoch_{best['epoch']:04d}.pt"
if destination.exists():
    if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
        raise RuntimeError("같은 이름의 다른 선택 파일이 있습니다. 덮어쓰지 않습니다.")
else:
    shutil.copy2(source, destination)
assert hashlib.sha256(destination.read_bytes()).hexdigest() == digest
epoch2 = next(item["mean_psnr_db"] for item in candidates if item["epoch"] == 2)
record = ROOT / "outputs/full/selection_epochs_1_to_8.json"
record.write_text(json.dumps({"validation_report": str(report_path),
    "selection_ids": ids, "candidate_epochs": list(range(1,9)),
    "selected_epoch": best["epoch"], "selected_source": str(source),
    "selected_copy": str(destination), "selected_sha256": digest,
    "mean_psnr_db": best["mean_psnr_db"], "gain_vs_epoch2_db": best["mean_psnr_db"]-epoch2,
    "tie_break": "earlier_epoch", "border_hr": 6, "data_range": 1,
    "pytorch_version": report["pytorch_version"],
    "previous_development_model_preserved": "checkpoints/full/srcnn_best.pt",
    "development_outputs_for_this_model": "not_yet_generated"}, indent=2), encoding="utf-8")
print(f"Selected epoch: {best['epoch']}")
print(f"Validation mean Y-PSNR: {best['mean_psnr_db']:.6f} dB")
print(f"Gain vs epoch 2: {best['mean_psnr_db']-epoch2:+.6f} dB")
print(f"Selected checkpoint: {destination}")
print(f"SHA-256: {digest}")
print(f"Selection record: {record}")
