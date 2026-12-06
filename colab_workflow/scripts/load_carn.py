"""공식 CARN 모델과 확인한 가중치의 일치 여부를 CPU에서 확인한다."""

from pathlib import Path
import hashlib
import subprocess
import sys

import torch

REPO = Path("/content/drive/MyDrive/SRCNN_CARN/external/CARN-pytorch")
commit = subprocess.check_output(
    ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
).strip()
if commit != "40d3514f81cccd680d846cd5ab07af35f2c8e0e2":
    raise RuntimeError("CARN 코드 버전이 이전 확인값과 다릅니다.")
CHECKPOINT = REPO / "checkpoint" / "carn.pth"
if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != "85a9dd798c164f7fc1d2c303de3b5780dbb732097144f9560f1ccb5105f67cbc":
    raise RuntimeError("CARN 가중치 파일의 SHA-256이 다릅니다.")
sys.path.insert(0, str(REPO / "carn"))
from model.carn import Net

carn = Net(multi_scale=True, group=1).float()
state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
result = carn.load_state_dict(state, strict=True)
carn.eval()
print("Model: CARN (multi_scale=True, group=1)")
print("Checkpoint: checkpoint/carn.pth")
print(f"Missing keys: {len(result.missing_keys)}")
print(f"Unexpected keys: {len(result.unexpected_keys)}")
print("Weight loading: OK")
