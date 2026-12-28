"""Recompute the ESC-50 results from clip labels using only Python's standard library."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def compare(actual, reference, location):
    for key, value in actual.items():
        saved = float(reference[key])
        require(math.isclose(saved, value, rel_tol=0, abs_tol=1e-10),
                f"{location}: {key} computed {value}, recorded {saved}")


def scores(rows, labels):
    truth = Counter(r["truth"] for r in rows)
    pred = Counter(r["prediction"] for r in rows)
    tp = Counter(r["truth"] for r in rows if r["truth"] == r["prediction"])
    report = {}
    for c in labels:
        report[c] = {
            "precision": tp[c] / pred[c] if pred[c] else 0,
            "recall": tp[c] / truth[c],
            "f1-score": 2 * tp[c] / (truth[c] + pred[c]),
            "support": truth[c],
        }
    correct = sum(tp.values())
    summary = dict(accuracy=correct / len(rows), correct=correct,
                   macro_f1=mean(row["f1-score"] for row in report.values()))
    return summary, report


def verify(folder):
    rows = table(folder / "final_2000_predictions.csv")
    require(len(rows) == len({r["filename"] for r in rows}) == 2000, "Expected 2,000 unique clips")
    labels = sorted({r["truth"] for r in rows})
    require(len(labels) == 50 and all(labels), "Expected 50 class labels")
    for r in rows:
        name = r["filename"]
        require(r["fold"] == name.split("-")[0], f"Fold disagrees with filename: {name}")
        require(r["prediction"] in labels, f"Unknown predicted label: {name}")
        require(r["correct"].strip().lower() == str(r["truth"] == r["prediction"]).lower(),
                f"Incorrect correctness flag: {name}")

    folds = table(folder / "fold_scores.csv")
    require(len(folds) == 5 and {int(f["fold"]) for f in folds} == set(range(1, 6)),
            "Expected one summary per fold")
    for fold in sorted(folds, key=lambda x: int(x["fold"])):
        key = fold["fold"]
        subset = [r for r in rows if r["fold"] == key]
        require(Counter(r["truth"] for r in subset) == {c: 8 for c in labels},
                f"Fold {key} should contain eight clips of every class")
        summary, _ = scores(subset, labels)
        compare(dict(summary, samples=len(subset)), fold, f"Fold {key}")
        print(f"Fold {key}   {summary['correct']}/{len(subset)}   "
              f"accuracy {summary['accuracy']:.2%}   macro-F1 {summary['macro_f1']:.3%}")

    pooled, report = scores(rows, labels)
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    compare(dict(pooled, total=len(rows)), metrics, "Pooled results")
    classes = table(folder / "class_report.csv")
    name_col = next(iter(classes[0]))
    saved = {r[name_col]: r for r in classes}
    require(len(saved) == len(classes) and set(labels) <= set(saved), "Incomplete class report")
    for label, values in report.items():
        compare(values, saved[label], label)
    print(f"Overall  {pooled['correct']}/{len(rows)}   accuracy {pooled['accuracy']:.2%}   "
          f"macro-F1 {pooled['macro_f1']:.3%}   errors {len(rows) - pooled['correct']}")
    print("Verified the overall metrics, five folds and 50 class scores.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path(__file__).resolve().parent / "results",
                        help="Folder containing Section 6 CSV files and metrics.json")
    try:
        verify(parser.parse_args().folder)
    except (OSError, KeyError, ValueError, IndexError) as error:
        parser.exit(1, f"Verification failed: {error}\n")
