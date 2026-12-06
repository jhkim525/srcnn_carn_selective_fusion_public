"""연결된 Google Drive에 실험 저장 폴더를 만든다."""

from pathlib import Path


DRIVE_ROOT = Path("/content/drive/MyDrive")
if not DRIVE_ROOT.is_dir():
    raise RuntimeError("MyDrive가 보이지 않습니다. Google Drive 연결을 확인하세요.")

PROJECT_DIR = DRIVE_ROOT / "SRCNN_CARN"
PROJECT_DIR.mkdir(exist_ok=True)
print(f"Experiment folder: {PROJECT_DIR}")
print(f"Folder exists: {PROJECT_DIR.is_dir()}")
