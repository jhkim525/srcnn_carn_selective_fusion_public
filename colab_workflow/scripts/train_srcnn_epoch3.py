"""본학습 2 epoch 완료 지점에서 3 epoch를 진행한다. 중간 저장부터 재개 가능."""

from pathlib import Path
import hashlib
import json
import shutil
import time
import torch

if "SRCNN" not in globals() or "SRCNNPatchBatches" not in globals():
    raise RuntimeError("SRCNN 및 데이터 로더 클래스 정의 셀을 먼저 실행하세요.")
if not torch.cuda.is_available():
    raise RuntimeError("GPU 연결을 확인하세요.")
ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
split = json.loads((ROOT / "data/srcnn_full_split.json").read_text())
train_ids = [f"{i:04d}" for i in range(1, 781)]
selection_ids = [f"{i:04d}" for i in range(781, 801)]
if split["train_ids"] != train_ids or split["checkpoint_selection_ids"] != selection_ids:
    raise RuntimeError("계획서의 본학습 분할과 다릅니다.")
DEST = ROOT / "checkpoints" / "full"
DEST.mkdir(parents=True, exist_ok=True)
LAST = DEST / "last.pt"
SOURCE = ROOT / "checkpoints/subset_10/srcnn_best.pt"
if not LAST.is_file():
    raise RuntimeError("본학습 last.pt가 없습니다. 2 epoch 체크포인트를 확인하세요.")
resume_check = torch.load(LAST, map_location="cpu", weights_only=True)
allowed = (resume_check["full_epoch"] == 2 and resume_check["cursor"] == 780) or (
    resume_check["full_epoch"] == 3 and 0 <= resume_check["cursor"] < 780
)
if not allowed:
    raise RuntimeError("3 epoch 시작·재개 상태가 아닙니다. 완료 후에는 검증부터 진행하세요.")
del resume_check
torch.manual_seed(44)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dataset = SRCNNPatchBatches(split["local_data_root"], train_ids, patches=16, input_size=64)
model = SRCNN().cuda().float()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.MSELoss()

if LAST.exists():
    state = torch.load(LAST, map_location="cpu", weights_only=True)
    if state["training_ids"] != train_ids or state["input_size"] != 64:
        raise RuntimeError("재개 파일의 설정이 맞지 않습니다.")
    model.load_state_dict(state["model_state_dict"], strict=True)
    optimizer.load_state_dict(state["optimizer_state_dict"])
    torch.set_rng_state(state["torch_rng_state"])
    torch.cuda.set_rng_state(state["cuda_rng_state"])
    epoch, order, cursor = state["full_epoch"], state["order"], state["cursor"]
    total_sse, total_pixels = state["epoch_sse"], state["epoch_pixels"]
    if cursor == len(order):
        epoch += 1
        order = torch.randperm(len(dataset)).tolist()
        cursor, total_sse, total_pixels = 0, 0.0, 0
else:
    source = torch.load(SOURCE, map_location="cpu", weights_only=True)
    model.load_state_dict(source["model_state_dict"], strict=True)
    optimizer.load_state_dict(source["optimizer_state_dict"])
    epoch, cursor, total_sse, total_pixels = 1, 0, 0.0, 0
    order = torch.randperm(len(dataset)).tolist()
    state = {"initial_checkpoint": str(SOURCE),
        "initial_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "initial_training_ids": source["training_ids"], "initial_steps": source["steps"],
        "training_ids": train_ids, "checkpoint_selection_ids": selection_ids,
        "input_size": 64, "patches_per_image": 16, "seed": 44,
        "full_training_seconds": 0.0, "full_epochs_mse": []}

previous_seconds = state["full_training_seconds"]
torch.cuda.synchronize()
start = time.perf_counter()
model.train()
print(f"Starting full epoch {epoch}, completed images {cursor}/780", flush=True)

def save_state():
    torch.cuda.synchronize()
    state.update({"model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(), "full_epoch": epoch,
        "order": order, "cursor": cursor, "epoch_sse": total_sse,
        "epoch_pixels": total_pixels, "full_steps": (epoch - 1) * len(dataset) + cursor,
        "learning_rate": optimizer.param_groups[0]["lr"],
        "full_training_seconds": previous_seconds + time.perf_counter() - start,
        "torch_rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state(),
        "selection": "not_validation_selected"})
    temporary = LAST.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(LAST)

for position in range(cursor, len(order)):
    batch = dataset[order[position]]
    inputs, targets = batch["inputs"].cuda(), batch["targets"].cuda()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", enabled=False):
        loss = criterion(model(inputs), targets)
    if not torch.isfinite(loss).item():
        raise RuntimeError("loss가 유한하지 않습니다. 마지막 저장 상태를 확인하세요.")
    loss.backward()
    optimizer.step()
    total_sse += loss.item() * targets.numel()
    total_pixels += targets.numel()
    cursor = position + 1
    if cursor % 100 == 0:
        save_state()
        print(f"Full epoch {epoch}: {cursor}/780, running MSE={total_sse/total_pixels:.9f}", flush=True)

state["full_epochs_mse"].append({"epoch": epoch, "mse": total_sse / total_pixels})
save_state()
archive = DEST / f"srcnn_full_epoch_{epoch:04d}.pt"
shutil.copy2(LAST, archive)
model.eval()
print(f"Full epoch completed: {epoch}")
print(f"Mean training MSE: {total_sse/total_pixels:.9f}")
print(f"Full-training steps: {state['full_steps']}")
print(f"Cumulative full-training seconds: {state['full_training_seconds']:.2f}")
print(f"Saved: {archive}")
