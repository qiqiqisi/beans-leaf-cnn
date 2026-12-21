"""固定种子、同预算对照。第一阶段只运行 Task 1 和 Task 2。"""
from dataclasses import replace


def first_stage(config):
    aug = replace(config, augmentation=True)
    return [
        replace(config, name="S"),
        replace(aug, name="A"),
        replace(config, name="D", dropout=0.3),
        replace(aug, name="AD", dropout=0.3),
        replace(aug, name="AB", use_batchnorm=True),
        replace(aug, name="ABD", use_batchnorm=True, dropout=0.3),
        replace(aug, name="I", model_name="improved"),
    ]


def target_from_validation(records):
    """按两种病害被误报为健康的比例选重点类别。完全相同时取编号小的。"""
    misses = [0, 0]
    totals = [0, 0]
    for record in records:
        matrix = record["validation"]["confusion_matrix"]
        for i in (0, 1):
            misses[i] += matrix[i][2]
            totals[i] += sum(matrix[i])
    rates = [m / t for m, t in zip(misses, totals)]
    return dict(focus_class=rates.index(max(rates)), missed=misses, totals=totals, rates=rates)


def custom_experiments(config):
    """控制变量。轻量化、整图增强、池化、调度和代价敏感训练分别对照。"""
    light = replace(config, name="G", model_name="optimized", augmentation=True,
                    use_batchnorm=True, dropout=0.3)
    whole = replace(light, name="W", augmentation_strategy="whole")
    mixed = replace(whole, name="M", local_share=0.25)
    scheduled = replace(mixed, name="C", scheduler_name="cosine")
    return [
        light, whole, mixed, scheduled,
        replace(scheduled, name="CW", use_class_weights=True),
        replace(scheduled, name="CS", sampler_strategy="focus"),
        replace(scheduled, name="CG", local_share=0.0),
        replace(scheduled, name="CR", augmentation_strategy="reference"),
    ]


def summarize_results(records):
    """每次独立训练一行，记录末轮间距和相邻验证准确率平均绝对变化。"""
    rows = []
    for record in records:
        config = record["config"]
        val, test = record["validation"], record["test"]
        history = record["history"]
        last = history[-1]
        changes = [abs(a["val_accuracy"] - b["val_accuracy"])
                   for a, b in zip(history, history[1:])]
        row = dict(name=config["name"], seed=config["seed"], model=config["model_name"],
                   best_epoch=record["best_epoch"], parameters=record["parameters"],
                   training_seconds=record["training_seconds"],
                   last_train=last["train_accuracy"], last_val=last["val_accuracy"],
                   gap=last["train_accuracy"] - last["val_accuracy"],
                   swing=sum(changes) / len(changes),
                   val_accuracy=val["accuracy"], val_macro_f1=val["macro_f1"])
        for key in ("accuracy", "precision", "recall", "macro_f1"):
            row["test_" + key] = test[key]
        for i, cls in enumerate(record["data"]["classes"]):
            row["recall_" + cls] = test["per_class"][cls]["recall"]
            for j, count in enumerate(test["confusion_matrix"][i]):
                row[f"cm{i}{j}"] = count
        rows.append(row)
    return rows
