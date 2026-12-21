"""冻结并测试后独立复核样本、权重、选轮、验证预测和测试指标。"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset

from config import Config
from data import CLASSES, folder, split_paths
from main import setup_device_and_seed, read, save
from models import build_model
from results import write_csv
from train import evaluate
from transforms import build_transforms


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit_data(config):
    paths = split_paths(config.data_dir, include_test=True)
    counts, fingerprints, image_info = {}, {}, Counter()
    seen = {}
    for split, root in paths.items():
        entries = []
        counts[split] = []
        for label in CLASSES:
            images = sorted((root / label).glob("*.jpg"))
            counts[split].append(len(images))
            for path in images:
                digest = sha256(path.read_bytes()).hexdigest()
                require(digest not in seen, f"相同文件 {path}, {seen.get(digest)}")
                seen[digest] = path
                entries.append(f"{label}/{path.name} {digest}\n")
                with Image.open(path) as img:
                    img.load()
                    image_info[f"{img.width}x{img.height} {img.mode}"] += 1
        fingerprints[split] = sha256("".join(entries).encode()).hexdigest()
    return dict(counts=counts, images=dict(image_info), unique_sha256=len(seen),
                split_sha256=fingerprints)


def clean_loader(ds, batch_size):
    # 一次解码，之后在所有选定权重上复用，避免多次读盘。
    xs, ys = zip(*ds)
    return DataLoader(TensorDataset(torch.stack(xs), torch.tensor(ys)), batch_size=batch_size)


def manual_metrics(preds, ds):
    require(len(preds) == len(ds), "预测数量错误")
    cm = np.zeros((3, 3), dtype=np.int64)
    for (src, target), row in zip(ds.samples, preds):
        require(Path(src) == Path(row["path"]) and target == row["true_label"], "路径错位")
        probs = np.array(row["probabilities"])
        require(probs.shape == (3,) and (probs >= 0).all() and np.isclose(probs.sum(), 1)
                and probs.argmax() == row["pred_label"] and probs.max() == row["confidence"],
                "概率异常")
        cm[target, row["pred_label"]] += 1
    tp = np.diag(cm)
    recall = tp / cm.sum(1)
    precision = tp / np.maximum(cm.sum(0), 1)
    f1 = 2 * tp / (cm.sum(1) + cm.sum(0))
    return dict(confusion_matrix=cm.tolist(), accuracy=tp.sum() / cm.sum(),
                precision=precision.mean(), recall=recall.mean(), macro_f1=f1.mean())


def verify(root):
    freeze = read(root / "freeze.json")
    base = Config(**freeze["runs"][0]["config"])
    audit = audit_data(base)
    require(audit["counts"] == read(root / "data.json")["counts"], "类别数量不符")
    val_tf = build_transforms(base)[1]
    data = {k: folder(v, val_tf) for k, v in split_paths(base.data_dir, True).items()}
    clean = {key: clean_loader(data[key], base.batch_size) for key in ("train", "val")}
    checks = []
    for run in freeze["runs"]:
        config = Config(**run["config"])
        device = setup_device_and_seed(config)
        out = root / config.name / str(config.seed)
        record = read(out / "train.json")
        require(len(record["history"]) == config.epochs or config.early_stopping_patience,
                "训练轮数不符")
        selected = max(record["history"], key=lambda h: (h["val_accuracy"], -h["val_loss"]))
        require(selected["epoch"] == run["best_epoch"] == record["best_epoch"] and
                selected["val_accuracy"] == run["val_accuracy"] == record["val_accuracy"],
                "选轮依据不符")
        require(sha256((out / "best.pt").read_bytes()).hexdigest() ==
                run["sha256"] == record["sha256"], "权重校验失败")
        model = build_model(config).to(device)
        model.load_state_dict(torch.load(out / "best.pt", weights_only=True, map_location=device))
        params = sum(p.numel() for p in model.parameters())
        require(record["parameters"] == params, "参数量不符")
        criterion = torch.nn.CrossEntropyLoss()
        # 不再次推理测试集。用落盘预测直接计算混淆矩阵及宏指标。
        val = evaluate(model, clean["val"], criterion, device)
        require([p["pred_label"] for p in read(out / "val_predictions.json")] == val["y_pred"],
                f"重载权重后的验证预测不符 {out}")
        require(np.isclose(val["loss"], selected["val_loss"], atol=1e-5), "验证损失不符")
        train = evaluate(model, clean["train"], criterion, device)
        for split, file, metrics in (("val", "val_predictions.json", record["validation"]),
                                     ("test", "predictions.json", read(out / "test.json"))):
            manual = manual_metrics(read(out / file), data[split])
            for k, v in manual.items():
                require(np.allclose(metrics[k], v, atol=1e-9, rtol=0), f"{split}/{k} 不一致")
        for name in ("history.png", "confusion.png", "correct.png", "errors.png"):
            with Image.open(out / name) as image:
                image.verify()
        checks.append(dict(name=config.name, seed=config.seed, epoch=run["best_epoch"],
                           clean_train=train["accuracy"], val=val["accuracy"],
                           gap=train["accuracy"] - val["accuracy"], sha256=run["sha256"]))
        print("Verified", config.name, config.seed, flush=True)
    audit["verified_runs"] = len(checks)
    audit["test_predictions"] = len(data["test"]) * len(checks)
    save(root / "summary" / "data_check.json", audit)
    write_csv(root / "summary" / "verified.csv", checks)
    print(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/study"))
    verify(parser.parse_args().out)
