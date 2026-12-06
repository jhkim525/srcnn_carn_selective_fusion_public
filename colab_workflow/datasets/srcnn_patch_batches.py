"""이미지 한 장을 필요할 때 읽고 같은 영상의 패치 묶음을 반환한다."""

from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class SRCNNPatchBatches(Dataset):
    def __init__(self, root, image_ids, patches=16, input_size=32):
        self.root = Path(root)
        self.image_ids = list(image_ids)
        self.patches = patches
        self.input_size = input_size
        if not self.image_ids or any(not 1 <= int(i) <= 780 for i in self.image_ids):
            raise ValueError("학습 ID는 0001–0780 안에서 지정하세요.")
        if patches < 1 or input_size <= 12:
            raise ValueError("패치 개수 또는 입력 크기를 확인하세요.")

    def __len__(self):
        return len(self.image_ids)

    def read_y(self, path):
        with Image.open(path) as image:
            rgb = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
        rgb = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
        return (16 + 65.481 * rgb[:, 0:1] + 128.553 * rgb[:, 1:2] + 24.966 * rgb[:, 2:3]) / 255.0

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        lr = self.read_y(self.root / f"DIV2K_train_LR_bicubic/X4/{image_id}x4.png")
        hr = self.read_y(self.root / f"DIV2K_train_HR/{image_id}.png")
        if hr.shape[-2:] != (lr.shape[-2] * 4, lr.shape[-1] * 4):
            raise RuntimeError(f"{image_id}: ×4 크기 불일치")
        up = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False, antialias=False)
        size = self.input_size
        inputs, targets = [], []
        for _ in range(self.patches):
            y = torch.randint(hr.shape[-2] - size + 1, (1,)).item()
            x = torch.randint(hr.shape[-1] - size + 1, (1,)).item()
            inputs.append(up[0, :, y:y+size, x:x+size])
            targets.append(hr[0, :, y+6:y+size-6, x+6:x+size-6])
        return {"inputs": torch.stack(inputs), "targets": torch.stack(targets), "image_id": image_id}
