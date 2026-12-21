"""多分类指标与按原始路径排列的样本预测。"""
from pathlib import Path
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import SequentialSampler

from train import evaluate


def compute_metrics(y_true, y_pred, class_names):
    labels = list(range(len(class_names)))
    p, r, f, counts = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    return dict(accuracy=float(accuracy_score(y_true, y_pred)),
                precision=float(p.mean()), recall=float(r.mean()), macro_f1=float(f.mean()),
                confusion_matrix=confusion_matrix(y_true, y_pred, labels=labels).tolist(),
                per_class={name: dict(precision=float(p[i]), recall=float(r[i]),
                                      f1=float(f[i]), support=int(counts[i]))
                           for i, name in enumerate(class_names)})


def prediction_records(result, loader):
    if not isinstance(loader.sampler, SequentialSampler):
        raise ValueError("评估集不能打乱")
    if result["y_true"] != loader.dataset.targets:
        raise ValueError("标签或预测长度与文件顺序不一致")
    return [dict(path=Path(path).as_posix(), true_label=t, pred_label=p,
                 confidence=probs[p], probabilities=probs)
            for (path, t), p, probs in zip(loader.dataset.samples, result["y_pred"],
                                           result["y_prob"])]


def evaluate_test(model, test_loader, criterion, device, class_names):
    result = evaluate(model, test_loader, criterion, device)
    metrics = compute_metrics(result["y_true"], result["y_pred"], class_names)
    metrics["loss"] = result["loss"]
    return metrics, prediction_records(result, test_loader)
