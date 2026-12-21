"""作业图表。使用无界面后端，服务器和 Windows 都能保存。"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image

NAMES = {"angular_leaf_spot": "Angular spot", "bean_rust": "Bean rust", "healthy": "Healthy"}
BLUE, ORANGE = "#176591", "#bd5026"


def finish(fig, path):
    fig.savefig(path, dpi=135, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_history(history, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), layout="constrained")
    x = [h["epoch"] for h in history]
    best = max(history, key=lambda r: (r["val_accuracy"], -r["val_loss"]))["epoch"]
    for ax, metric, title in zip(axes, ("loss", "accuracy"), ("Cross-entropy", "Accuracy")):
        for key, label, color in (("train", "Train", BLUE), ("val", "Validation", ORANGE)):
            ax.plot(x, [h[key + "_" + metric] for h in history], "o-", label=label,
                    markersize=3.5, color=color)
        ax.axvline(best, ls=":", color="#556372", label=f"Selected epoch {best}")
        ax.set(xlabel="Epoch", ylabel=title, xticks=x, title=title)
        ax.grid(axis="y", alpha=.2)
        ax.legend(fontsize=8)
    finish(fig, output_path)


def matrix_panel(ax, matrix, class_names, title):
    cm = np.asarray(matrix)
    vmax = max(cm.sum(axis=1).max(), 1)
    heat = ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
    labels = [NAMES.get(c, c) for c in class_names]
    ids = range(len(labels))
    ax.set(xticks=list(ids), yticks=list(ids), xticklabels=labels, yticklabels=labels,
           xlabel="Predicted", ylabel="True", title=title)
    ax.tick_params(labelsize=8)
    for i in ids:
        for j in ids:
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=11,
                    color="white" if cm[i, j] > 0.55 * vmax else "#122236")
    return heat


def plot_confusion_matrix(matrix, class_names, output_path):
    fig, ax = plt.subplots(figsize=(4.8, 4), layout="constrained")
    heat = matrix_panel(ax, matrix, class_names, "Test confusion matrix · raw counts")
    fig.colorbar(heat, ax=ax, shrink=.84, label="Images")
    finish(fig, output_path)


def plot_prediction_examples(predictions, class_names, output_path, correct=False, max_images=9):
    # 按真实类别轮流取置信度高的样本，不由人手挑选最好看的图片。
    buckets = []
    for i in range(len(class_names)):
        subset = [p for p in predictions if p["true_label"] == i
                  and (p["pred_label"] == i) == correct]
        buckets.append(sorted(subset, key=lambda p: p["confidence"]))
    examples = []
    while any(buckets) and len(examples) < max_images:
        for bucket in buckets:
            if bucket and len(examples) < max_images:
                examples.append(bucket.pop())
    cols = min(3, max(1, len(examples)))
    rows = max(1, math.ceil(len(examples) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.5 * rows),
                             layout="constrained", squeeze=False)
    fig.suptitle(("Correct" if correct else "Incorrect") +
                 " predictions    |    True → predicted  ·  softmax", fontsize=12)
    for ax in axes.flat:
        ax.axis("off")
    if not examples:
        axes[0, 0].text(.5, .5, "No matching samples", ha="center")
    for ax, p in zip(axes.flat, examples):
        path = Path(p["path"])
        with Image.open(path) as img:
            ax.imshow(img.convert("RGB"))
        labels = [NAMES.get(class_names[p[k]], class_names[p[k]])
                  for k in ("true_label", "pred_label")]
        ax.set_title(f"{labels[0]} → {labels[1]}  {p['confidence']:.1%}\n{path.name}",
                     fontsize=8.5, color=BLUE if correct else ORANGE)
    finish(fig, output_path)


def overview(grouped, classes, destination):
    """每组一条三种子均值曲线，矩阵只画事先固定的第一个种子。"""
    rows = math.ceil(len(grouped) / 3)
    fig, axes = plt.subplots(rows, 3, figsize=(12.4, rows * 3.25), layout="constrained",
                             squeeze=False)
    seed = next(iter(grouped.values()))[0]["config"]["seed"]
    fig.suptitle(f"Test confusion matrices   /   seed {seed}   /   raw image counts", fontsize=15)
    for ax, (name, runs) in zip(axes.flat, grouped.items()):
        matrix_panel(ax, runs[0]["test"]["confusion_matrix"], classes, name)
    for ax in list(axes.flat)[len(grouped):]:
        ax.axis("off")
    finish(fig, destination / "matrices.png")
    for metric in ("accuracy", "loss"):
        fig, axes = plt.subplots(rows, 3, figsize=(12.4, rows * 2.45), layout="constrained",
                                 squeeze=False)
        fig.suptitle(f"{metric.capitalize()}   /   mean over seeds   /   shaded bands = ±1 SD",
                     fontsize=15)
        for ax, (name, runs) in zip(axes.flat, grouped.items()):
            for split, label, color in (("train", "Train", BLUE), ("val", "Validation", ORANGE)):
                seq = [r["history"] for r in runs]
                x = np.arange(1, min(map(len, seq)) + 1)
                v = np.array([[s[t-1][split + "_" + metric] for t in x] for s in seq])
                u = v.mean(axis=0)
                sd = v.std(axis=0, ddof=1 if len(seq) > 1 else 0)
                ax.plot(x, u, "o-", color=color, markersize=3, label=label)
                ax.fill_between(x, u - sd, u + sd, color=color, alpha=.14)
            ax.set(title=name, xlabel="Epoch", ylabel=metric.capitalize(), xticks=x)
            if metric == "accuracy":
                ax.set_ylim(0, 1.04)
            ax.legend(fontsize=7, loc="lower right" if metric == "accuracy" else "upper right")
            ax.grid(axis="y", alpha=.2)
        for ax in list(axes.flat)[len(grouped):]:
            ax.axis("off")
        finish(fig, destination / (metric + ".png"))
