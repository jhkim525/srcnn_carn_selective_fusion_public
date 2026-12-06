"""검증을 완료한 본학습 1·2 epoch 중 개발 분석용 모델을 선택한다."""

from pathlib import Path
import hashlib
import json
import shutil
import torch

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
ids = [f"{i:04d}" for i in range(781, 801)]
candidates = []
for epoch in (1, 2):
    report = json.loads((ROOT / f"outputs/full/epoch_{epoch:04d}_validation.json").read_text())
    if [row["image_id"] for row in report["images"]] != ids:
        raise RuntimeError("검증 이미지 목록이 계획서와 다릅니다.")
    if report["border_hr"] != 6 or report["data_range"] != 1 or report["sse_dtype"] != "float64":
        raise RuntimeError("검증 설정이 다릅니다.")
    path = ROOT / f"checkpoints/full/srcnn_full_epoch_{epoch:04d}.pt"
    if Path(report["checkpoint"]) != path:
        raise RuntimeError("검증 기록의 체크포인트 경로가 다릅니다.")
    candidates.append({"epoch": epoch, "path": str(path),
        "mean_psnr_db": report["mean_psnr"]["srcnn"],
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
best = max(candidates, key=lambda item: item["mean_psnr_db"])
state = torch.load(best["path"], map_location="cpu", weights_only=True)
if state["cursor"] != 780 or state["training_ids"] != [f"{i:04d}" for i in range(1, 781)]:
    raise RuntimeError("선택한 모델의 학습 완료 상태를 확인하세요.")
selected = ROOT / "checkpoints/full/srcnn_best.pt"
shutil.copy2(best["path"], selected)
digest = hashlib.sha256(selected.read_bytes()).hexdigest()
assert digest == best["sha256"]
record = ROOT / "outputs/full/checkpoint_selection.json"
record.write_text(json.dumps({"purpose": "development_analysis", "candidates": candidates,
    "selection_ids": ids, "criterion": "mean_image_y_psnr", "tie_break": "earlier_epoch",
    "selected_epoch": best["epoch"], "selected_source": best["path"],
    "selected_copy": str(selected), "selected_sha256": digest,
    "mean_psnr_db": best["mean_psnr_db"], "border_hr": 6, "data_range": 1,
    "sse_dtype": "float64", "inference_dtype": "float32",
    "training_input_size": 64, "training_patches_per_image": 16}, indent=2), encoding="utf-8")
print(f"Selected full epoch: {best['epoch']}")
print(f"Validation mean Y-PSNR: {best['mean_psnr_db']:.6f} dB")
print(f"Selected checkpoint: {selected}")
print(f"SHA-256: {digest}")
print(f"Selection record: {record}")
