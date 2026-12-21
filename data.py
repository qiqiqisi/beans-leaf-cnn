"""兼容随作业下发的目录和 README 中的 beans/val 布局。"""
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms as T
from torchvision.datasets.folder import pil_loader

from transforms import build_transforms

CLASSES = ["angular_leaf_spot", "bean_rust", "healthy"]


def split_paths(data_dir, include_test=False):
    root = Path(data_dir)
    roots = [r for r in (root, root / "beans") if (r / "train").is_dir()]
    if len(roots) != 1:
        raise ValueError(f"{root} 下找不到唯一的 train 目录，请明确指定 --data")
    root = roots[0]
    vals = [p for p in (root / "val", root / "validation") if p.is_dir()]
    if len(vals) != 1:
        raise ValueError("须有且只有一个 val 或 validation")
    paths = {"train": root / "train", "val": vals[0]}
    if include_test:
        paths["test"] = root / "test"
    return paths


@lru_cache(maxsize=3200)
def resized(path, size, modified):
    # 只缓存第一步固定缩放后的 PIL 图像，增强每轮重新抽取。
    return T.Resize(size)(pil_loader(path))


def folder(path, transform):
    resize, *tail = transform.transforms
    if not isinstance(resize, T.Resize):
        raise ValueError("缓存仅适用于以 Resize 开头的预处理")

    def load_image(filename):
        return resized(filename, tuple(resize.size), Path(filename).stat().st_mtime_ns)

    ds = datasets.ImageFolder(path, transform=T.Compose(tail), loader=load_image)
    if ds.classes != CLASSES or ds.class_to_idx != dict(zip(CLASSES, range(3))):
        raise ValueError(f"类别不一致 {ds.class_to_idx}")
    return ds


def build_custom_sampler(train_dataset, config):
    if config.sampler_strategy != "focus" or config.focus_class is None:
        raise ValueError("重采样需要指定 focus 和病害编号")
    weights = [config.focus_weight if t == config.focus_class else 1.0
               for t in train_dataset.targets]
    return WeightedRandomSampler(weights, len(weights), replacement=True,
                                 generator=torch.Generator().manual_seed(config.seed))


def build_dataloaders(config, include_test=True):
    train_tf, fixed = build_transforms(config)
    paths = split_paths(config.data_dir, include_test)
    result = {"classes": CLASSES, "counts": {}, "batch_shapes": {}}
    for split, path in paths.items():
        training = split == "train"
        ds = folder(path, train_tf if training else fixed)
        counts = [ds.targets.count(i) for i in range(config.num_classes)]
        if min(counts) == 0:
            raise ValueError(f"{split} 有空类别")
        sampler = build_custom_sampler(ds, config) if training and config.sampler_strategy else None
        loader = DataLoader(ds, batch_size=config.batch_size, sampler=sampler,
                            shuffle=training and sampler is None,
                            generator=torch.Generator().manual_seed(config.seed))
        # 独立顺序批次检查，不消耗正式训练的抽样顺序或随机增强序列。
        with torch.random.fork_rng(devices=[]):
            x, y = next(iter(DataLoader(ds, batch_size=config.batch_size)))
        if tuple(x.shape) != (len(y), 3, config.image_size, config.image_size):
            raise ValueError(f"{split} 张量形状异常 {x.shape}")
        result["batch_shapes"][split] = [list(x.shape), list(y.shape)]
        result[split + "_loader"] = loader
        result["counts"][split] = counts
    result["class_to_idx"] = result["train_loader"].dataset.class_to_idx
    result["train_class_counts"] = result["counts"]["train"]
    return result
