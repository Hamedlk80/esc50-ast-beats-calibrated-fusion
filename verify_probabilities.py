"""Audit the recorded ESC-50 run, including its probability arrays. Requires NumPy."""
import hashlib
import json
from pathlib import Path

import numpy as np

from verify_results import require, table, verify

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def read_npz(name):
    with np.load(RESULTS / name, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def probabilities(a, n, label):
    require(a.shape == (n, 50) and np.isfinite(a).all(), f"Invalid array: {label}")
    require((a >= 0).all() and (a <= 1).all(), f"Out of range: {label}")
    np.testing.assert_allclose(a.sum(axis=1), 1, atol=1e-6, rtol=0, err_msg=label)


def main():
    verify(RESULTS)
    manifest = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(json.dumps(manifest["protocol"], sort_keys=True).encode()).hexdigest()
    require(digest[:20] == manifest["signature"], "Protocol signature mismatch")
    rows = table(RESULTS / "final_2000_predictions.csv")
    pooled = read_npz("final_2000_probabilities.npz")
    labels, files = pooled["class_names"], pooled["filenames"]
    truth, folds = pooled["truth"], pooled["folds"]
    filenames_digest = hashlib.sha256("\n".join(files).encode()).hexdigest()
    require(filenames_digest == manifest["protocol"]["dataset_filenames_sha256"],
            "Filename order differs from the training protocol")
    np.testing.assert_array_equal(labels, sorted({r["truth"] for r in rows}))
    np.testing.assert_array_equal(files, [r["filename"] for r in rows])
    np.testing.assert_array_equal(folds, [int(r["fold"]) for r in rows])
    np.testing.assert_array_equal(labels[truth], [r["truth"] for r in rows])
    for key in ("P_calibrated", "P_beats6", "P_final"):
        probabilities(pooled[key], len(rows), key)
    predicted = pooled["P_final"].argmax(axis=1)
    np.testing.assert_array_equal(labels[predicted], [r["prediction"] for r in rows])
    # Each array was independently saved in float32. Compare at float32 precision.
    fused = 0.9 * pooled["P_calibrated"] + 0.1 * pooled["P_beats6"]
    np.testing.assert_allclose(fused, pooled["P_final"], rtol=0, atol=2e-7)
    np.testing.assert_array_equal(fused.argmax(axis=1), predicted)
    max_gap = 0.0
    for fold in range(1, 6):
        outer = folds == fold
        inner = folds == (2 if fold == 1 else 1)
        cfg = json.loads((RESULTS / f"fold{fold}_calibration.json").read_text(encoding="utf-8"))
        require(cfg["fold"] == fold, f"Calibration file mismatch in fold {fold}")
        require(all(0.2 <= cfg[key] <= 5 for key in ("T_ast", "T_beats4")), "Temperature outside bounds")
        saved = read_npz(f"final_outer{fold}_probabilities.npz")
        np.testing.assert_array_equal(saved["class_names"], labels)
        np.testing.assert_array_equal(saved["truth"], truth[outer])
        np.testing.assert_array_equal(saved["filenames"], files[outer])
        for key, pooled_key, field in [
            ("P_calibrated_equal", "P_calibrated", "calibrated_accuracy"),
            ("P_beats6", "P_beats6", "beats6_accuracy"),
            ("P_final", "P_final", "final_accuracy"),
        ]:
            arr = saved[key]
            reference = pooled[pooled_key][outer]
            probabilities(arr, 400, key)
            max_gap = max(max_gap, float(np.max(np.abs(arr - reference))))
            np.testing.assert_allclose(arr, reference, rtol=0, atol=2e-7)
            np.testing.assert_array_equal(arr.argmax(1), reference.argmax(1))
            require(np.isclose((arr.argmax(1) == truth[outer]).mean(), cfg[field]), field)
        for blocks in (4, 6):
            stem = f"beats_last{blocks}_outer{fold}"
            cache = read_npz(stem + "_probabilities.npz")
            require(cache["signature"].item() == manifest["signature"], stem)
            np.testing.assert_array_equal(cache["filenames"], files[outer])
            np.testing.assert_array_equal(cache["val_filenames"], files[inner])
            probabilities(cache["inner_prob"], 400, stem)
            probabilities(cache["outer_prob"], 400, stem)
            if blocks == 6:
                np.testing.assert_array_equal(cache["outer_prob"], saved["P_beats6"])
            history = table(RESULTS / (stem + "_history.csv"))
            require(all(int(r["fold"]) == fold and int(r["last_n"]) == blocks for r in history), stem)
            validation = [r for r in history if r["phase"] == "inner"]
            refit = [int(r["epoch"]) for r in history if r["phase"] == "refit"]
            best = int(max(validation, key=lambda r: float(r["f1"]))["epoch"])
            require(best == cfg[f"best_epoch{blocks}"] == cache["best_epoch"].item(), stem)
            require(refit == list(range(1, best + 1)), stem)
    print(f"Maximum difference between per-fold and pooled probabilities: {max_gap:.3g}")
    print("All 2,000 final class predictions agree across the CSV, folds and pooled probabilities.")
    print("Verified the run signature, saved branch arrays, epoch selections and final fusion.")


if __name__ == "__main__":
    main()
