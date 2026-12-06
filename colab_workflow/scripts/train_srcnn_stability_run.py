"""epoch7에서 LR1e-4로10epoch 보완: 자체준비·검증·best저장·중단재개."""

from pathlib import Path
import hashlib
import json
import math
import shutil
import time
import zipfile
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
RUN_NAME = "stability_epoch7_lr1e4_v1"
EXTRA_EPOCHS, TRAIN_COUNT = 10, 780
LEARNING_RATE, SEED = 0.0001, 44
INPUT_SIZE, PATCHES, BORDER = 64, 16, 6
EXPECTED_SOURCE = "9ccd89e223b46c341b9ee3024ed4a587f16dc05e6b58c27eb165cc1be931e1ca"


def validate_progress(epoch, cursor, phase):
    if not 0 <= epoch <= EXTRA_EPOCHS or not 0 <= cursor <= TRAIN_COUNT:
        raise RuntimeError("재개 epoch 또는 진행 위치가 잘못됐습니다.")
    valid = ((phase == "validation" and epoch == 0 and cursor == 0)
             or (phase == "training" and 1 <= epoch <= EXTRA_EPOCHS and cursor < TRAIN_COUNT)
             or (phase == "validation" and epoch >= 1 and cursor == TRAIN_COUNT)
             or (phase == "complete" and epoch == EXTRA_EPOCHS and cursor == TRAIN_COUNT))
    if not valid:
        raise RuntimeError("재개 단계와 진행 위치가 맞지 않습니다.")


class SRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 9)
        self.conv2 = nn.Conv2d(64, 32, 1)
        self.conv3 = nn.Conv2d(32, 1, 5)

    def forward(self, x, padded=False):
        x = F.relu(self.conv1(F.pad(x, (4, 4, 4, 4)) if padded else x))
        x = F.relu(self.conv2(x))
        return self.conv3(F.pad(x, (2, 2, 2, 2)) if padded else x)


def atomic_torch_save(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def atomic_json_save(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_y(path):
    with Image.open(path) as image:
        if image.mode != "RGB":
            raise RuntimeError(f"RGB 이미지가 아닙니다: {path}")
        array = np.array(image, dtype=np.float32) / 255.0
    rgb = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    return (16 + 65.481*rgb[:, 0:1] + 128.553*rgb[:, 1:2] + 24.966*rgb[:, 2:3]) / 255


def read_pair(image_id):
    lr = read_y(LOCAL / f"DIV2K_train_LR_bicubic/X4/{image_id}x4.png")
    hr = read_y(LOCAL / f"DIV2K_train_HR/{image_id}.png")
    if hr.shape[-2:] != (lr.shape[-2]*4, lr.shape[-1]*4):
        raise RuntimeError(f"{image_id}: LR·HR ×4 대응 오류")
    up = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False, antialias=False)
    return up, hr


def training_batch(image_id):
    up, hr = read_pair(image_id)
    inputs, targets = [], []
    for _ in range(PATCHES):
        y = torch.randint(hr.shape[-2]-INPUT_SIZE+1, (1,)).item()
        x = torch.randint(hr.shape[-1]-INPUT_SIZE+1, (1,)).item()
        inputs.append(up[0, :, y:y+INPUT_SIZE, x:x+INPUT_SIZE])
        targets.append(hr[0, :, y+6:y+INPUT_SIZE-6, x+6:x+INPUT_SIZE-6])
    return torch.stack(inputs).cuda(), torch.stack(targets).cuda()


def validate_model():
    model.eval()
    rows = []
    for image_id in validation_ids:
        up, hr = read_pair(image_id)
        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
            output = model(up.cuda(), padded=True).cpu()
        if output.shape != hr.shape or not torch.isfinite(output).all().item():
            raise RuntimeError(f"{image_id}: 검증 출력 오류")
        target = hr[..., 6:-6, 6:-6].double()
        row = {"image_id": image_id, "valid_pixels": target.numel()}
        for name, value in (("srcnn", output), ("bicubic", up)):
            error = value.clamp(16/255, 235/255)[..., 6:-6, 6:-6].double()-target
            sse = error.square().sum().item()
            if not math.isfinite(sse) or sse <= 0:
                raise RuntimeError(f"{image_id}: SSE를 확인하세요.")
            row[f"{name}_sse"] = sse
            row[f"{name}_psnr"] = -10*math.log10(sse/target.numel())
        rows.append(row)
    return {"images": rows, "mean_srcnn_psnr": math.fsum(r["srcnn_psnr"] for r in rows)/20,
            "mean_bicubic_psnr": math.fsum(r["bicubic_psnr"] for r in rows)/20}


if not ROOT.is_dir() or not torch.cuda.is_available():
    raise RuntimeError("Drive 연결과 GPU 설정이 필요합니다.")
SOURCE = ROOT / "checkpoints/full/selected_epoch_0007.pt"
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != EXPECTED_SOURCE:
    raise RuntimeError("시작 모델이 선택한 7 epoch 파일과 다릅니다.")
CHECKPOINTS = ROOT / "checkpoints" / RUN_NAME
OUTPUT = ROOT / "outputs" / RUN_NAME
CHECKPOINTS.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)
RESUME = CHECKPOINTS / "resume.pt"
train_ids = [f"{i:04d}" for i in range(1, 781)]
validation_ids = [f"{i:04d}" for i in range(781, 801)]
LOCAL = Path("/content/srcnn_data")
dataset_files = {}
for kind, archive_name, folder in (
    ("lr", "DIV2K_train_LR_bicubic_X4.zip", "DIV2K_train_LR_bicubic/X4"),
    ("hr", "DIV2K_train_HR.zip", "DIV2K_train_HR"),
):
    archive_path = ROOT / "data/archives" / archive_name
    with zipfile.ZipFile(archive_path) as archive:
        for index, image_id in enumerate(train_ids+validation_ids, 1):
            member = f"{folder}/{image_id}{'x4' if kind == 'lr' else ''}.png"
            path = LOCAL / member
            if not path.is_file():
                archive.extract(member, LOCAL)
            dataset_files[member] = hashlib.sha256(path.read_bytes()).hexdigest()
            if index % 200 == 0:
                print(f"Data check {kind}: {index}/800", flush=True)
dataset_digest = hashlib.sha256(json.dumps(dataset_files, sort_keys=True).encode()).hexdigest()
config = {"run": RUN_NAME, "source_sha256": EXPECTED_SOURCE,
    "dataset_manifest_sha256": dataset_digest, "training_ids": train_ids,
    "validation_ids": validation_ids, "extra_epochs": EXTRA_EPOCHS,
    "learning_rate": LEARNING_RATE, "seed": SEED, "input_size": INPUT_SIZE,
    "patches_per_image": PATCHES, "border_hr": BORDER, "data_range": 1,
    "inference_dtype": "float32", "sse_dtype": "float64", "tf32": False,
    "pytorch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0), "selection": "validation image-mean Y-PSNR; earlier checkpoint wins exact ties",
    "numpy_version": str(np.__version__)}
config_path = OUTPUT / "config.json"
if config_path.exists() and json.loads(config_path.read_text()) != config:
    raise RuntimeError("기존 실행의 환경·데이터·설정과 다릅니다. 같은 폴더에 섞지 않습니다.")
atomic_json_save(config, config_path)
atomic_json_save(dataset_files, OUTPUT / "dataset_manifest.json")
torch.manual_seed(SEED)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
model = SRCNN().cuda().float()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
if RESUME.exists():
    saved = torch.load(RESUME, map_location="cpu", weights_only=True)
    if saved["config"] != config:
        raise RuntimeError("재개 체크포인트 설정이 다릅니다.")
    model.load_state_dict(saved["model_state_dict"], strict=True)
    optimizer.load_state_dict(saved["optimizer_state_dict"])
    state = saved["progress"]
    validate_progress(state["epoch"], state["cursor"], state["phase"])
    torch.set_rng_state(saved["torch_rng_state"])
    torch.cuda.set_rng_state(saved["cuda_rng_state"])
else:
    source = torch.load(SOURCE, map_location="cpu", weights_only=True)
    if source["full_epoch"] != 7 or source["cursor"] != 780 or source["training_ids"] != train_ids:
        raise RuntimeError("시작 모델의 학습 구간 또는 완료 상태가 다릅니다.")
    model.load_state_dict(source["model_state_dict"], strict=True)
    optimizer.load_state_dict(source["optimizer_state_dict"])
    for group in optimizer.param_groups:
        group["lr"] = LEARNING_RATE
    state = {"epoch": 0, "cursor": 0, "phase": "validation", "order": [],
        "epoch_sse": 0.0, "epoch_pixels": 0, "history": [],
        "best_psnr": None, "best_epoch": None, "elapsed_seconds": 0.0}
if any(group["lr"] != LEARNING_RATE for group in optimizer.param_groups):
    raise RuntimeError("재개 학습률이 다릅니다.")
previous_seconds = state["elapsed_seconds"]
torch.cuda.synchronize()
start = time.perf_counter()


def checkpoint_payload():
    torch.cuda.synchronize()
    state["elapsed_seconds"] = previous_seconds+time.perf_counter()-start
    return {"config": config, "progress": state,
        "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state()}


def save_resume():
    validate_progress(state["epoch"], state["cursor"], state["phase"])
    atomic_torch_save(checkpoint_payload(), RESUME)


save_resume()
criterion = nn.MSELoss()
while state["phase"] != "complete":
    epoch = state["epoch"]
    if state["phase"] == "training":
        model.train()
        print(f"Extra epoch {epoch}/10: resume at {state['cursor']}/780", flush=True)
        for position in range(state["cursor"], TRAIN_COUNT):
            inputs, targets = training_batch(train_ids[state["order"][position]])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=False):
                loss = criterion(model(inputs), targets)
            if not torch.isfinite(loss).item():
                raise RuntimeError("학습 loss가 유한하지 않습니다.")
            loss.backward()
            optimizer.step()
            state["epoch_sse"] += loss.item()*targets.numel()
            state["epoch_pixels"] += targets.numel()
            state["cursor"] = position+1
            if state["cursor"] % 100 == 0:
                save_resume()
                print(f"  {state['cursor']}/780, MSE={state['epoch_sse']/state['epoch_pixels']:.9f}", flush=True)
        del inputs, targets, loss
        state["phase"] = "validation"
        save_resume()
    if state["phase"] == "validation":
        print(f"Validation: extra epoch {epoch} (20 images)", flush=True)
        report = validate_model()
        mean = report["mean_srcnn_psnr"]
        improved = state["best_psnr"] is None or mean > state["best_psnr"]
        history_row = {"extra_epoch": epoch,
            "training_mse": state["epoch_sse"]/state["epoch_pixels"] if epoch else None,
            "validation_psnr": mean, "bicubic_psnr": report["mean_bicubic_psnr"]}
        state["history"].append(history_row)
        if improved:
            state["best_psnr"], state["best_epoch"] = mean, epoch
        archive = CHECKPOINTS / f"extra_epoch_{epoch:04d}.pt"
        atomic_torch_save(checkpoint_payload(), archive)
        if improved:
            temporary = CHECKPOINTS / "best.pt.tmp"
            shutil.copyfile(archive, temporary)
            temporary.replace(CHECKPOINTS / "best.pt")
        atomic_json_save({"config": config, **history_row, **report}, OUTPUT / f"validation_{epoch:04d}.json")
        print(f"Extra epoch {epoch}: val={mean:.6f} dB, best={state['best_psnr']:.6f} (extra {state['best_epoch']})", flush=True)
        if epoch == EXTRA_EPOCHS:
            state["phase"] = "complete"
        else:
            state.update({"epoch": epoch+1, "phase": "training", "cursor": 0,
                "order": torch.randperm(TRAIN_COUNT).tolist(), "epoch_sse": 0.0, "epoch_pixels": 0})
        save_resume()

history = state["history"]
assert len(history) == EXTRA_EPOCHS+1
best_path = CHECKPOINTS / "best.pt"
best_hash = hashlib.sha256(best_path.read_bytes()).hexdigest()
baseline = history[0]["validation_psnr"]
summary = {"config": config, "history": history, "best_extra_epoch": state["best_epoch"],
    "best_validation_psnr": state["best_psnr"], "baseline_validation_psnr": baseline,
    "best_gain_vs_start_db": state["best_psnr"]-baseline, "best_checkpoint": str(best_path),
    "best_sha256": best_hash, "completed_extra_epochs": EXTRA_EPOCHS,
    "elapsed_seconds_excluding_data_preparation": state["elapsed_seconds"],
    "note": "extra epoch0 is the starting epoch7 model; no development or final images used"}
atomic_json_save(summary, OUTPUT / "summary.json")
fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
axes[0].plot([r["extra_epoch"] for r in history[1:]], [r["training_mse"] for r in history[1:]], marker="o")
axes[0].set_title("Training MSE (sampled patches)")
axes[0].set_xlabel("Extra epoch")
axes[1].plot([r["extra_epoch"] for r in history], [r["validation_psnr"] for r in history], marker="o", label="SRCNN")
axes[1].axhline(baseline, color="gray", linestyle="--", label="Starting epoch7")
axes[1].set_title("Validation20 image-mean Y-PSNR")
axes[1].set_xlabel("Extra epoch (0 = starting model)")
axes[1].set_ylabel("PSNR (dB)")
axes[1].legend()
png = OUTPUT / "training_validation_curves.png"
fig.savefig(png, dpi=200)
fig.savefig(png.with_suffix(".pdf"))
plt.show()
print(f"Completed extra epochs: {EXTRA_EPOCHS}")
print(f"Starting epoch7 validation PSNR: {baseline:.6f} dB")
print(f"Best extra epoch: {state['best_epoch']}")
print(f"Best validation PSNR: {state['best_psnr']:.6f} dB")
print(f"Best gain vs start: {state['best_psnr']-baseline:+.6f} dB")
print(f"Best checkpoint: {best_path}")
print(f"SHA-256: {best_hash}")
print(f"Summary: {OUTPUT/'summary.json'}")
print(f"Figure: {png}")
del model, optimizer
