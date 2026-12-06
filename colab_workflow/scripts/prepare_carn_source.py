"""공식 CARN 저장소를 Drive에 내려받고 코드 버전을 기록한다."""

from pathlib import Path
import json
import subprocess

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
if not ROOT.is_dir():
    raise RuntimeError("Drive 연결과 실험 저장 폴더를 확인하세요.")
URL = "https://github.com/nmhkahn/CARN-pytorch.git"
REPO = ROOT / "external" / "CARN-pytorch"
REPO.parent.mkdir(parents=True, exist_ok=True)
if not REPO.exists():
    subprocess.run(["git", "clone", URL, str(REPO)], check=True)
origin = subprocess.check_output(
    ["git", "-C", str(REPO), "remote", "get-url", "origin"], text=True
).strip()
if origin != URL:
    raise RuntimeError(f"예상한 공식 저장소와 다릅니다: {origin}")
commit = subprocess.check_output(
    ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
).strip()
record = ROOT / "carn_source.json"
record.write_text(json.dumps({"repository": URL, "commit": commit}, indent=2), encoding="utf-8")
print(f"Repository: {origin}")
print(f"Commit: {commit}")
print(f"Code folder: {REPO}")
print(f"Source record: {record}")
