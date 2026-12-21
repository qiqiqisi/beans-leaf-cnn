"""按样本统计，按验证集选轮。测试集不参与训练。"""
import copy
import time

import torch
from torch import nn


def build_criterion(config, train_class_counts, device):
    if not config.use_class_weights:
        return nn.CrossEntropyLoss()
    if config.focus_class is None:
        raise ValueError("必须先用验证结果确定重点类别")
    weights = torch.ones(len(train_class_counts), device=device)
    weights[config.focus_class] = config.focus_weight
    return nn.CrossEntropyLoss(weight=weights)


def build_optimizer_and_scheduler(model, config):
    opt = torch.optim.Adam(model.parameters(), lr=config.learning_rate,
                           weight_decay=config.weight_decay)
    scheduler = None
    if config.scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=config.epochs, eta_min=config.learning_rate / 20)
    return opt, scheduler


def _epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = total_weight = hits = 0
    labels, probs = [], []
    n = 0
    with torch.set_grad_enabled(training):
        for images, y in loader:
            images, y = images.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            else:
                labels.append(y)
                probs.append(logits.softmax(dim=1))
            # 加权交叉熵的 mean 分母是当前批次的标签权重之和。
            weight = len(y) if criterion.weight is None else criterion.weight[y].sum()
            total_loss += loss.detach() * weight
            total_weight += weight
            hits += (logits.argmax(1) == y).sum()
            n += len(y)
    result = {"loss": (total_loss / total_weight).item(), "accuracy": hits.item() / n}
    if not training:
        probability = torch.cat(probs).cpu()
        result.update(y_true=torch.cat(labels).tolist(), y_pred=probability.argmax(1).tolist(),
                      y_prob=probability.tolist())
    return result


def train_one_epoch(model, loader, criterion, optimizer, device):
    return _epoch(model, loader, criterion, device, optimizer)


def evaluate(model, loader, criterion, device):
    return _epoch(model, loader, criterion, device)


def fit(model, train_loader, val_loader, criterion, optimizer, scheduler, config, device):
    # 即便训练加权，也统一用普通交叉熵比较验证和测试损失。
    eval_loss = nn.CrossEntropyLoss()
    history = []
    best_key = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        train = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val = evaluate(model, val_loader, eval_loss, device)
        history.append(dict(epoch=epoch, train_loss=train["loss"], val_loss=val["loss"],
                            train_accuracy=train["accuracy"], val_accuracy=val["accuracy"],
                            lr=optimizer.param_groups[0]["lr"]))
        key = (val["accuracy"], -val["loss"])
        if best_key is None or key > best_key:
            best_key, best_epoch = key, epoch
            best = copy.deepcopy(model.state_dict())
            best_val = val
        if scheduler is not None:
            scheduler.step()
        print(f"{config.name}/{config.seed}  {epoch:2}  "
              f"train {train['accuracy']:.4f}  val {val['accuracy']:.4f}  "
              f"loss {val['loss']:.4f}", flush=True)
        if (config.early_stopping_patience and epoch >= 5 and
                epoch - best_epoch >= config.early_stopping_patience):
            break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    model.load_state_dict(best)
    return dict(model=model, history=history, val_accuracy=best_key[0],
                best_epoch=best_epoch, validation=best_val, training_seconds=seconds,
                parameters=sum(p.numel() for p in model.parameters()))
