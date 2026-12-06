"""실제로 실행 중인 Colab 환경 정보를 Drive에 기록한다."""

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch


PROJECT_DIR = Path("/content/drive/MyDrive/SRCNN_CARN")
if not PROJECT_DIR.is_dir():
    raise RuntimeError("실험 저장 폴더가 없습니다. Drive 연결과 폴더를 확인하세요.")

environment = {
    "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    "python_version": platform.python_version(),
    "pytorch_version": str(torch.__version__),
    "pytorch_cuda_version": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}
output_path = PROJECT_DIR / "environment.json"
output_path.write_text(json.dumps(environment, indent=2), encoding="utf-8")
print(f"Saved: {output_path}")
print(output_path.read_text(encoding="utf-8"))
