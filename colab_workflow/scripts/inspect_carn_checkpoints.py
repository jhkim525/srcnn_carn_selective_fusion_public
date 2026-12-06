"""공식 저장소의 가중치 후보 목록과 파일 해시를 기록한다."""

from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
REPO = ROOT / "external" / "CARN-pytorch"
commit = subprocess.check_output(
    ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
).strip()
if commit != "40d3514f81cccd680d846cd5ab07af35f2c8e0e2":
    raise RuntimeError(f"코드 버전이 이전 확인값과 다릅니다: {commit}")
files = sorted(
    p for p in (REPO / "checkpoint").rglob("*")
    if p.is_file() and p.suffix.lower() in {".pth", ".pt", ".ckpt"}
)
if not files:
    raise RuntimeError("checkpoint 폴더에 가중치 파일이 없습니다.")
records = []
for path in files:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    relative = path.relative_to(REPO).as_posix()
    records.append({"path": relative, "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
    print(f"File: {relative}")
    print(f"Bytes: {path.stat().st_size}")
    print(f"SHA-256: {digest.hexdigest()}")
output = ROOT / "carn_checkpoint_inventory.json"
output.write_text(json.dumps({"commit": commit, "files": records}, indent=2), encoding="utf-8")
print(f"Saved: {output}")
