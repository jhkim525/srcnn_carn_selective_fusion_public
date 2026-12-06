"""100회 모델에서 100 epoch를 추가 학습하고 10 epoch마다 저장한다."""

from pathlib import Path
import time
import torch
from torch.utils.data import DataLoader

if "SRCNN" not in globals() or "SRCNNPatchBatches" not in globals():
    raise RuntimeError("SRCNN 및 데이터 로더 클래스 정의 셀을 먼저 실행하세요.")
if not torch.cuda.is_available():
    raise RuntimeError("GPU 연결을 확인하세요.")
ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
checkpoint = torch.load(ROOT / "checkpoints/subset_10/srcnn_last.pt", map_location="cpu", weights_only=True)
if checkpoint["steps"] != 100 or checkpoint["epochs"] != 10:
    raise RuntimeError("시작 체크포인트가 예상한 100회 모델과 다릅니다.")
SEED, EXTRA_EPOCHS = 43, 100
torch.manual_seed(SEED)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dataset = SRCNNPatchBatches("/content/srcnn_data", checkpoint["training_ids"], patches=16, input_size=32)
loader = DataLoader(dataset, batch_size=None, shuffle=True, num_workers=0)
continued_model = SRCNN().cuda().float()
continued_model.load_state_dict(checkpoint["model_state_dict"], strict=True)
optimizer = torch.optim.Adam(continued_model.parameters(), lr=checkpoint["learning_rate"])
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
criterion = torch.nn.MSELoss()
history = list(checkpoint["training_mse_per_epoch"])
steps = checkpoint["steps"]
DEST = ROOT / "checkpoints/subset_10/extended"
DEST.mkdir(parents=True, exist_ok=True)
continued_model.train()
torch.cuda.synchronize()
start = time.perf_counter()
for offset in range(1, EXTRA_EPOCHS + 1):
    total_sse, total_pixels = 0.0, 0
    for batch in loader:
        inputs, targets = batch["inputs"].cuda(), batch["targets"].cuda()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=False):
            loss = criterion(continued_model(inputs), targets)
        if not torch.isfinite(loss).item():
            raise RuntimeError("loss가 유한하지 않습니다. 실행을 중단합니다.")
        loss.backward()
        optimizer.step()
        total_sse += loss.item() * targets.numel()
        total_pixels += targets.numel()
        steps += 1
    history.append(total_sse / total_pixels)
    epoch = checkpoint["epochs"] + offset
    if offset % 10 == 0:
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        path = DEST / f"srcnn_epoch_{epoch:04d}.pt"
        state = {**checkpoint, "model_state_dict": continued_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "epochs": epoch, "steps": steps,
            "training_mse_per_epoch": history, "continuation_seed": SEED,
            "continuation_seconds": elapsed, "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(), "selection": "not_validation_selected"}
        torch.save(state, path)
        print(f"Epoch {epoch}: MSE={history[-1]:.9f}, total steps={steps}, seconds={elapsed:.2f}")
continued_model.eval()
print(f"Saved checkpoints: {DEST}")
print(f"Final checkpoint: {path}")
