"""공식 DIV2K validation HR 압축 파일을 Drive에 보관한다."""

from pathlib import Path
import subprocess
import zipfile

ROOT = Path("/content/drive/MyDrive/SRCNN_CARN")
if not ROOT.is_dir():
    raise RuntimeError("Drive 연결과 실험 저장 폴더를 확인하세요.")
ARCHIVES = ROOT / "data" / "archives"
ARCHIVES.mkdir(parents=True, exist_ok=True)
URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
DEST = ARCHIVES / "DIV2K_valid_HR.zip"
PART = DEST.with_suffix(".zip.part")
if not DEST.exists():
    subprocess.run(
        ["wget", "--continue", "--tries=3", "--timeout=60", "--output-document", str(PART), URL],
        check=True,
    )
candidate = DEST if DEST.exists() else PART
with zipfile.ZipFile(candidate) as archive:
    bad_file = archive.testzip()
    if bad_file is not None:
        raise RuntimeError(f"ZIP 검사 실패: {bad_file}")
    names = [name for name in archive.namelist() if name.lower().endswith(".png")]
    expected = {f"DIV2K_valid_HR/{i:04d}.png" for i in range(801, 901)}
    if set(names) != expected or len(names) != 100:
        raise RuntimeError("예상한 HR 이미지 100장 목록과 다릅니다.")
if candidate == PART:
    PART.rename(DEST)
print(f"Saved: {DEST}")
print(f"Size (MiB): {DEST.stat().st_size / 1024**2:.1f}")
print(f"HR images: {len(names)}")
print("ZIP check: OK")
