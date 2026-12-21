"""在相同的 64 通道上比较全局均值和高响应区域。"""
from torch import nn

from .simple_cnn import conv_blocks


class OptimizedCNN(nn.Module):
    def __init__(self, num_classes=3, local_share=0.25):
        super().__init__()
        if not 0 <= local_share <= 1:
            raise ValueError("local_share 应介于 0 和 1")
        self.features = conv_blocks(batchnorm=True)
        self.local_share = local_share
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, num_classes))

    def pool(self, features):
        # 每个通道 16×16 个位置，取其中最大的 16 个。各通道独立选择。
        x = features.flatten(2)
        avg = x.mean(2)
        if self.local_share == 0:
            return avg
        k = max(1, x.size(-1) // 16)
        high = x.topk(k, dim=2).values.mean(2)
        return avg + self.local_share * (high - avg)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))
