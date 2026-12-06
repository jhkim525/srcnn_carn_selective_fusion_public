"""개발 구간 0801–0840의 공식 LR–HR 40쌍만 임시 디스크에 준비한다."""

from pathlib import Path
import json
import zipfile
from PIL import Image

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
LOCAL = Path("/content/srcnn_carn_development")
ids = [f"{i:04d}" for i in range(801, 841)]
selection = json.loads((ROOT / "outputs/full/checkpoint_selection.json").read_text())
config = json.loads((ROOT / "configs/evaluation_masks.json").read_text())
with zipfile.ZipFile(ROOT / "data/archives/DIV2K_valid_LR_bicubic_X4.zip") as lr_zip, zipfile.ZipFile(
    ROOT / "data/archives/DIV2K_valid_HR.zip"
) as hr_zip:
    for index, image_id in enumerate(ids, 1):
        lr_name = f"DIV2K_valid_LR_bicubic/X4/{image_id}x4.png"
        hr_name = f"DIV2K_valid_HR/{image_id}.png"
        lr_zip.extract(lr_name, LOCAL)
        hr_zip.extract(hr_name, LOCAL)
        with Image.open(LOCAL / lr_name) as lr, Image.open(LOCAL / hr_name) as hr:
            lr.load()
            hr.load()
            if lr.mode != "RGB" or hr.mode != "RGB" or hr.size != (lr.width*4, lr.height*4):
                raise RuntimeError(f"{image_id}: RGB 또는 ×4 크기 대응 실패")
        if index % 10 == 0:
            print(f"Prepared development pairs: {index}/40", flush=True)
path = ROOT / "data/development_split.json"
path.write_text(json.dumps({"purpose": "oracle_and_rule_development", "image_ids": ids,
    "local_data_root": str(LOCAL), "local_storage_is_temporary": True,
    "srcnn_sha256": selection["selected_sha256"],
    "carn_sha256": "85a9dd798c164f7fc1d2c303de3b5780dbb732097144f9560f1ccb5105f67cbc",
    "evaluation_masks": config, "final_evaluation_ids_excluded": [f"{i:04d}" for i in range(841, 901)]},
    indent=2), encoding="utf-8")
print("Development IDs: 0801-0840 (40 images)")
print("RGB and scale checks: 40/40 OK")
print(f"Temporary data folder: {LOCAL}")
print(f"Split record: {path}")
