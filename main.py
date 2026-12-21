"""单次运行或分阶段对比，训练阶段绝不构造测试加载器。"""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np
import torch

from config import Config
from data import build_dataloaders
from experiments import first_stage
from models import build_model
from test import compute_metrics, prediction_records
from train import build_criterion, build_optimizer_and_scheduler, fit


def setup_device_and_seed(config):
    device = torch.device(config.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    return device


def save(path, result):
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf8")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def run_dir(config):
    return Path(config.output_dir) / config.name / str(config.seed)


def train_run(config):
    config.validate()
    device = setup_device_and_seed(config)
    out = run_dir(config)
    out.mkdir(parents=True, exist_ok=False)
    loaders = build_dataloaders(config, include_test=False)
    model = build_model(config).to(device)
    criterion = build_criterion(config, loaders["train_class_counts"], device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config)
    # 在计时前完成确定性解码与缩放，批次增强及验证仍在计时内。
    for split in ("train", "val"):
        ds = loaders[split + "_loader"].dataset
        for path, _ in ds.samples:
            ds.loader(path)
    # 使不同结构的随机变换从同一状态开始。数据顺序另用独立生成器。
    torch.manual_seed(config.seed)
    record = fit(model, loaders["train_loader"], loaders["val_loader"], criterion,
                 optimizer, scheduler, config, device)
    state = record.pop("model").cpu().state_dict()
    checkpoint = out / "best.pt"
    torch.save(state, checkpoint)
    val = record.pop("validation")
    validation = compute_metrics(val["y_true"], val["y_pred"], loaders["classes"])
    validation["loss"] = val["loss"]
    record.update(config=asdict(config), validation=validation,
                  device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                  version=str(torch.__version__), sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                  data={k: v for k, v in loaders.items() if not k.endswith("_loader")})
    save(out / "val_predictions.json", prediction_records(val, loaders["val_loader"]))
    save(out / "train.json", record)
    return record


def train_group(configs):
    for c in configs:
        path = run_dir(c) / "train.json"
        if path.exists():
            record = read(path)
            if (record["config"] != asdict(c) or
                    record["sha256"] != sha256((path.parent / "best.pt").read_bytes()).hexdigest()):
                raise ValueError(f"已有结果和目标不一致，请另选 --out 目录 {path}")
            continue
        train_run(c)


def plan(base, seeds, include_second):
    from experiments import custom_experiments, target_from_validation

    first = [c for seed in seeds for c in first_stage(replace(base, seed=seed))]
    if not include_second:
        return first
    train_group(first)
    target = target_from_validation([read(run_dir(c) / "train.json") for c in first])
    print("Validation focus:", target, flush=True)
    save(Path(base.output_dir) / "focus.json", target)
    second = [c for seed in seeds for c in custom_experiments(
        replace(base, seed=seed, focus_class=target["focus_class"]))]
    return first + second


def freeze(configs):
    """先核对全部权重和验证指标并写入清单，之后才访问测试图片。"""
    manifest = []
    scores = {}
    for c in configs:
        out = run_dir(c)
        r = read(out / "train.json")
        if r["config"] != asdict(c) or r["sha256"] != sha256((out / "best.pt").read_bytes()).hexdigest():
            raise ValueError(f"配置或权重不匹配 {out}")
        score = r["validation"]["macro_f1"]
        manifest.append(dict(config=asdict(c), sha256=r["sha256"], best_epoch=r["best_epoch"],
                             val_accuracy=r["val_accuracy"], val_macro_f1=score))
        if c.model_name == "optimized":
            scores.setdefault(c.name, []).append(score)
    means = {name: float(np.mean(v)) for name, v in scores.items()}
    selected = max(means, key=means.get) if means else configs[0].name
    result = dict(runs=manifest, task3_val_f1=means, selected=selected)
    path = Path(configs[0].output_dir) / "freeze.json"
    if path.exists() and read(path) != result:
        raise ValueError("清单已锁定。换一个 --out 目录进行新实验")
    if not path.exists():
        save(path, result)
    print("Validation choice:", selected, means, flush=True)
    return result


def test_frozen(root):
    from test import evaluate_test

    frozen = read(root / "freeze.json")
    configs = [Config(**item["config"]) for item in frozen["runs"]]
    if freeze(configs) != frozen:
        raise ValueError("冻结记录不一致")
    loaders = build_dataloaders(configs[0])
    for c in configs:
        out = run_dir(c)
        if (out / "test.json").exists():
            if not (out / "predictions.json").exists():
                raise ValueError(f"{out} 缺少逐图预测")
            continue
        device = setup_device_and_seed(c)
        model = build_model(c)
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True))
        metrics, preds = evaluate_test(model.to(device), loaders["test_loader"],
                                       torch.nn.CrossEntropyLoss(), device, loaders["classes"])
        save(out / "predictions.json", preds)
        save(out / "test.json", metrics)
        print(c.name, c.seed, "test", round(metrics["accuracy"], 4), flush=True)
    save(root / "data.json", {k: v for k, v in loaders.items() if not k.endswith("_loader")})


def run_experiment(config):
    """一个配置、一个目录。正式批量实验用下方 all 命令统一冻结。"""
    from results import export

    train_group([config])
    freeze([config])
    root = Path(config.output_dir)
    test_frozen(root)
    export(root)
    return dict(**read(run_dir(config) / "train.json"), test=read(run_dir(config) / "test.json"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", nargs="?", default="single",
                        choices=["single", "first", "second", "test", "plots", "all"])
    parser.add_argument("--data", default=Config.data_dir)
    parser.add_argument("--out", help="新实验请用新目录")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    single = args.stage == "single"
    root = Path(args.out or ("outputs/single" if single else "outputs/study"))
    base = Config(data_dir=args.data, output_dir=root.as_posix(), seed=args.seeds[0])
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("不能重复种子")
    if single:
        run_experiment(base)
        return
    if args.stage in ("first", "second", "all"):
        configs = plan(base, args.seeds, args.stage != "first")
        train_group(configs)
        if args.stage != "first":
            freeze(configs)
    if args.stage in ("test", "all"):
        test_frozen(root)
    if args.stage in ("test", "plots", "all"):
        from results import export
        export(root)


if __name__ == "__main__":
    main()
