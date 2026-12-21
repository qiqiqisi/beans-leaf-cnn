"""分开固定缩放和在线随机变换，验证及测试始终只做确定性预处理。"""
import torch
from torchvision import transforms as T
from torchvision.transforms import functional as F

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def normalize():
    return [T.ToTensor(), T.Normalize(MEAN, STD)]


class QuarterTurn:
    """正方形图像旋转整倍数个 90°，不切掉四角。"""

    def __call__(self, image):
        return F.rotate(image, 90 * int(torch.randint(4, (1,))))


def build_custom_transforms(config):
    return T.Compose([
        T.Resize((config.image_size, config.image_size)),
        QuarterTurn(), T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.10, contrast=0.10),
        *normalize(),
    ])


def build_transforms(config):
    size = config.image_size
    fixed = T.Compose([T.Resize((size, size)), *normalize()])
    if not config.augmentation:
        return fixed, fixed
    if config.augmentation_strategy == "whole":
        return build_custom_transforms(config), fixed
    if config.augmentation_strategy != "reference":
        raise ValueError(config.augmentation_strategy)
    # 完整保留老师给的增强顺序与幅度。
    return T.Compose([
        T.Resize((144, 144)),
        T.RandomResizedCrop(size, scale=(0.8, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        *normalize(),
    ]), fixed
