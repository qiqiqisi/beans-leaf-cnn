"""从保存的逐图记录计算配对变化，可直接对仓库中的 evidence 运行。"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


def load_predictions(path):
    grouped = defaultdict(dict)
    with path.open(encoding="utf8") as file:
        for row in csv.DictReader(file):
            key = (row["name"], int(row["seed"]))
            image = row["image"]
            if image in grouped[key]:
                raise ValueError(f"重复的文件名 {key} {image}")
            grouped[key][image] = int(row["true"]), int(row["pred"])
    return grouped


def paired(before, after):
    if before.keys() != after.keys():
        raise ValueError("两组样本不匹配")
    fixed = [0] * 3
    lost = [0] * 3
    before_miss = [0, 0]
    after_miss = [0, 0]
    for image, (label, old) in before.items():
        actual, new = after[image]
        if actual != label:
            raise ValueError(f"标签不一致 {image}")
        fixed[label] += int(old != label and new == label)
        lost[label] += int(old == label and new != label)
        if label != 2:
            before_miss[label] += int(old == 2)
            after_miss[label] += int(new == 2)
    return dict(fixed=sum(fixed), lost=sum(lost), net=sum(fixed) - sum(lost),
                net_spot=fixed[0]-lost[0], net_rust=fixed[1]-lost[1],
                net_healthy=fixed[2]-lost[2], spot_missed_before=before_miss[0],
                spot_missed_after=after_miss[0], rust_missed_before=before_miss[1],
                rust_missed_after=after_miss[1])


def compare(root):
    results = load_predictions(root / "predictions.csv")
    seeds = sorted({s for _, s in results})
    pairs = ["S-A", "S-D", "D-AD", "A-AD", "A-AB", "AB-ABD", "AD-ABD",
             "A-I", "ABD-G", "G-W", "W-M", "M-C", "C-CW", "C-CS", "CG-C", "CR-C"]
    for name in ("G", "W", "M", "C", "CW", "CS", "CG", "CR"):
        pairs.extend(["S-" + name, "I-" + name])
    rows = []
    for pair in pairs:
        old, new = pair.split("-")
        for s in seeds:
            diff = paired(results[old, s], results[new, s])
            rows.append(dict(before=old, after=new, seed=s, **diff))
    with (root / "paired.csv").open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} paired comparisons in {root / 'paired.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=Path("evidence"))
    compare(parser.parse_args().root)
