"""소규모 학습 10쌍·체크포인트 선택 20쌍을 Colab 임시 디스크에 준비한다."""

from pathlib import Path
import json
import zipfile
from PIL import Image

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
LOCAL = Path("/content/srcnn_data")
train_ids = [f"{i:04d}" for i in range(1, 11)]
selection_ids = [f"{i:04d}" for i in range(781, 801)]
assert not set(train_ids) & set(selection_ids)
with zipfile.ZipFile(ROOT / "data/archives/DIV2K_train_LR_bicubic_X4.zip") as lr_zip, zipfile.ZipFile(
    ROOT / "data/archives/DIV2K_train_HR.zip"
) as hr_zip:
    for image_id in train_ids + selection_ids:
        lr_name = f"DIV2K_train_LR_bicubic/X4/{image_id}x4.png"
        hr_name = f"DIV2K_train_HR/{image_id}.png"
        lr_zip.extract(lr_name, LOCAL)
        hr_zip.extract(hr_name, LOCAL)
        with Image.open(LOCAL / lr_name) as lr, Image.open(LOCAL / hr_name) as hr:
            lr.load()
            hr.load()
            if lr.mode != "RGB" or hr.mode != "RGB":
                raise RuntimeError(f"{image_id}: RGB가 아닙니다.")
            if hr.size != (lr.width * 4, lr.height * 4):
                raise RuntimeError(f"{image_id}: ×4 크기가 맞지 않습니다.")
record = ROOT / "data" / "srcnn_subset_split.json"
record.write_text(json.dumps({"purpose": "small_scale_training", "train_ids": train_ids,
    "checkpoint_selection_ids": selection_ids, "local_data_root": str(LOCAL),
    "local_storage_is_temporary": True}, indent=2), encoding="utf-8")
print("Training IDs: 0001-0010 (10 images)")
print("Checkpoint selection IDs: 0781-0800 (20 images)")
print("RGB and scale checks: 30/30 OK")
print(f"Temporary data folder: {LOCAL}")
print(f"Split record: {record}")
