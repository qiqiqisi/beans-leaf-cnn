"""原始 SimpleCNN 的默认结构不变。可单独开关 BN 和隐藏层 Dropout。"""
from torch import nn


def conv_blocks(batchnorm):
    layers = []
    for cin, cout in ((3, 16), (16, 32), (32, 64)):
        layers.append(nn.Conv2d(cin, cout, 3, padding=1))
        if batchnorm:
            layers.append(nn.BatchNorm2d(cout))
        layers.extend([nn.ReLU(), nn.MaxPool2d(2)])
    return nn.Sequential(*layers)


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=3, batchnorm=False, dropout=0.0):
        super().__init__()
        self.features = conv_blocks(batchnorm)
        head = [nn.Flatten(), nn.Linear(64 * 16 * 16, 128), nn.ReLU()]
        if dropout:
            head.append(nn.Dropout(dropout))
        self.classifier = nn.Sequential(*head, nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))
