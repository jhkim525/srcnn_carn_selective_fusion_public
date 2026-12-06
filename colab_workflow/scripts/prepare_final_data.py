"""동결 설정과 평가 검사 통과를 확인하고 최종60쌍을 준비한다."""
from pathlib import Path
import hashlib
import json
import zipfile
from PIL import Image

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
LOCAL = Path("/content/srcnn_carn_final")
config_path = ROOT/"configs/final_evaluation_stability_v1.json"
config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
assert config_sha == "73febdb2f593cc10f20e4bfdbbd27b72ad4f1b23a4164602f44ab22b112f0754"
config = json.loads(config_path.read_text())
checks = json.loads((ROOT/"outputs/final_stability_v1/evaluator_checks.json").read_text())
assert checks["status"]=="passed" and checks["config_sha256"]==config_sha
assert checks["core_sha256"]=="d0a2bb5908baaf3061db82b9b39e86e0260db22a2a3c71e022812231ab29cd78"
ids = [f"{i:04d}" for i in range(841,901)]
assert config["final_ids"] == ids
assert not set(ids)&set(config["development_ids"])
images = []
with zipfile.ZipFile(ROOT/"data/archives/DIV2K_valid_LR_bicubic_X4.zip") as lz, zipfile.ZipFile(ROOT/"data/archives/DIV2K_valid_HR.zip") as hz:
    for index,image_id in enumerate(ids,1):
        names = (f"DIV2K_valid_LR_bicubic/X4/{image_id}x4.png", f"DIV2K_valid_HR/{image_id}.png")
        hashes = []
        for archive,name in zip((lz,hz),names):
            path = LOCAL/name
            path.parent.mkdir(parents=True,exist_ok=True)
            content = archive.read(name)  # ZIP CRC is checked on read.
            expected = hashlib.sha256(content).hexdigest()
            if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
                temp = path.with_suffix(".png.tmp")
                temp.write_bytes(content)
                temp.replace(path)
            hashes.append(expected)
        with Image.open(LOCAL/names[0]) as lr, Image.open(LOCAL/names[1]) as hr:
            lr.load(); hr.load()
            if lr.mode!="RGB" or hr.mode!="RGB" or hr.size!=(lr.width*4,lr.height*4):
                raise RuntimeError(f"{image_id}: RGB 또는 ×4 대응 실패")
            images.append({"image_id":image_id,"lr_size_wh":list(lr.size),"hr_size_wh":list(hr.size),
                "lr_sha256":hashes[0],"hr_sha256":hashes[1]})
        if index%10==0:
            print(f"Prepared final pairs: {index}/60",flush=True)
record = {"purpose":"frozen_final_evaluation", "config_sha256":config_sha,"image_ids":ids,
    "local_data_root":str(LOCAL),"local_storage_is_temporary":True,"images":images,
    "metrics_computed":False}
path = ROOT/"data/final_split_stability_v1.json"
if path.exists() and json.loads(path.read_text())!=record:
    raise RuntimeError("기존 최종 데이터 기록과 다릅니다. 덮어쓰지 않습니다.")
temp = path.with_suffix(".json.tmp")
temp.write_text(json.dumps(record,indent=2),encoding="utf-8")
temp.replace(path)
print("Final IDs: 0841-0900 (60 images)")
print("RGB, scale and file checks: 60/60 OK")
print("Metrics computed: False")
print(f"Temporary data folder: {LOCAL}")
print(f"Split record: {path}")
