"""从落盘记录重建全部统计和图，绝不重跑网络。"""
import csv
import json
from collections import defaultdict
from pathlib import Path
import statistics

import numpy as np

from experiments import summarize_results
from test import compute_metrics
from visualize import (overview, plot_history, plot_confusion_matrix,
                       plot_prediction_examples)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_predictions(rows, expected, names):
    actual = compute_metrics([r["true_label"] for r in rows],
                             [r["pred_label"] for r in rows], names)
    if any(expected[k] != v for k, v in actual.items()):
        raise ValueError("逐图结果与已保存指标不一致")
    for r in rows:
        probs = r["probabilities"]
        if (not np.isclose(sum(probs), 1) or r["pred_label"] != int(np.argmax(probs))
                or max(probs) != r["confidence"]):
            raise ValueError(r["path"])


def export(root):
    frozen = read(root / "freeze.json")
    data = read(root / "data.json")
    classes = data["classes"]
    summary = root / "summary"
    summary.mkdir(exist_ok=True)
    records, epochs, val_cm, predictions = [], [], [], []
    grouped = defaultdict(list)
    for item in frozen["runs"]:
        c = item["config"]
        name, seed = c["name"], c["seed"]
        out = root / name / str(seed)
        r = read(out / "train.json")
        if r["sha256"] != item["sha256"] or r["best_epoch"] != item["best_epoch"]:
            raise ValueError("选轮和冻结信息不符")
        r["test"] = read(out / "test.json")
        preds = read(out / "predictions.json")
        check_predictions(preds, r["test"], classes)
        check_predictions(read(out / "val_predictions.json"), r["validation"], classes)
        records.append(r)
        grouped[name].append(r)
        epochs.extend(dict(name=name, seed=seed, **row) for row in r["history"])
        val_cm.append(dict(name=name, seed=seed, **{
            f"cm{i}{j}": n for i, row in enumerate(r["validation"]["confusion_matrix"])
            for j, n in enumerate(row)}))
        predictions.extend(dict(name=name, seed=seed, image=Path(p["path"]).name,
                                true=p["true_label"], pred=p["pred_label"],
                                confidence=p["confidence"]) for p in preds)
        plot_history(r["history"], out / "history.png")
        plot_confusion_matrix(r["test"]["confusion_matrix"], classes, out / "confusion.png")
        for correct, file in ((True, "correct.png"), (False, "errors.png")):
            plot_prediction_examples(preds, classes, out / file, correct=correct)
        print(f"Verified and plotted {name}/{seed}", flush=True)
    rows = summarize_results(records)
    aggregated = []
    for key, runs in grouped.items():
        group = [row for row in rows if row["name"] == key]
        fields = [k for k in group[0] if k not in ("name", "seed", "model", "parameters",
                                                   "best_epoch") and not k.startswith("cm")]
        means = dict(name=key, seeds=len(group), parameters=group[0]["parameters"])
        for col in fields:
            vs = [r[col] for r in group]
            means[col] = statistics.mean(vs)
            means[col + "_sd"] = statistics.stdev(vs) if len(vs) > 1 else None
        aggregated.append(means)
    write_csv(summary / "runs.csv", rows)
    write_csv(summary / "comparison.csv", aggregated)
    write_csv(summary / "history.csv", epochs)
    write_csv(summary / "validation_cm.csv", val_cm)
    write_csv(summary / "predictions.csv", predictions)
    overview(grouped, classes, summary)
    print("Saved", summary)
