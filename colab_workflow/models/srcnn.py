"""계획서의 Y 채널 9–1–5 SRCNN. 학습과 추론에서 같은 가중치를 사용한다."""

import torch.nn as nn
import torch.nn.functional as F


class SRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=9)
        self.conv2 = nn.Conv2d(64, 32, kernel_size=1)
        self.conv3 = nn.Conv2d(32, 1, kernel_size=5)

    def forward(self, x, padded=False):
        if padded:
            x = F.pad(x, (4, 4, 4, 4))
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        if padded:
            x = F.pad(x, (2, 2, 2, 2))
        return self.conv3(x)
