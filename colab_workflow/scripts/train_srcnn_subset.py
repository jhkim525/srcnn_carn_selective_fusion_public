"""SRCNN 및 Dataset 정의 셀 실행 후 10장 단기 학습을 수행한다."""

from pathlib import Path
import json
import time
import torch
from torch.utils.data import DataLoader

if "SRCNN" not in globals() or "SRCNNPatchBatches" not in globals():
    raise RuntimeError("SRCNN 및 데이터 로더 정의 셀을 먼저 실행하세요.")
if not torch.cuda.is_available():
    raise RuntimeError("GPU 연결을 확인하세요.")
ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
split = json.loads((ROOT / "data/srcnn_subset_split.json").read_text())
SEED, EPOCHS, LEARNING_RATE = 42, 10, 0.001
torch.manual_seed(SEED)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dataset = SRCNNPatchBatches(split["local_data_root"], split["train_ids"], patches=16, input_size=32)
loader = DataLoader(dataset, batch_size=None, shuffle=True, num_workers=0)
subset_model = SRCNN().to(device="cuda", dtype=torch.float32)
optimizer = torch.optim.Adam(subset_model.parameters(), lr=LEARNING_RATE)
criterion = torch.nn.MSELoss()
history = []
steps = 0
torch.cuda.synchronize()
start = time.perf_counter()
subset_model.train()
for epoch in range(1, EPOCHS + 1):
    total_sse, total_pixels = 0.0, 0
    for batch in loader:
        inputs, targets = batch["inputs"].cuda(), batch["targets"].cuda()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=False):
            loss = criterion(subset_model(inputs), targets)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"epoch {epoch}: loss가 유한하지 않습니다.")
        loss.backward()
        optimizer.step()
        total_sse += loss.item() * targets.numel()
        total_pixels += targets.numel()
        steps += 1
    mean_loss = total_sse / total_pixels
    history.append(mean_loss)
    print(f"Epoch {epoch}/{EPOCHS}: training MSE={mean_loss:.9f}")
torch.cuda.synchronize()
elapsed = time.perf_counter() - start
subset_model.eval()
DEST = ROOT / "checkpoints" / "subset_10"
DEST.mkdir(parents=True, exist_ok=True)
path = DEST / "srcnn_last.pt"
torch.save({"model_state_dict": subset_model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
    "seed": SEED, "epochs": EPOCHS, "steps": steps, "learning_rate": LEARNING_RATE,
    "training_ids": split["train_ids"], "checkpoint_selection_ids": split["checkpoint_selection_ids"],
    "patches_per_image": 16, "input_size": 32, "training_mse_per_epoch": history,
    "elapsed_seconds": elapsed, "purpose": "small_scale_training", "selection": "last_not_validation_selected"}, path)
print(f"Training steps: {steps}")
print(f"Training seconds (including data loading): {elapsed:.2f}")
print(f"Saved: {path}")
