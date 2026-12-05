"""Training-only cellwise climatology baseline for the dedicated three-class task.

This baseline uses only four-class training labels dated 2004-01-10 through
2014-01-01, merges classes 2 and 3 into M>=6, applies symmetric add-one
smoothing within each cell, and evaluates on the frozen ETAS test labels.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--bundle', type=Path, default=Path('data_bundle'), help='Directory containing released saved arrays')
parser.add_argument('--output', type=Path, required=True, help='New output JSON file')
args = parser.parse_args()
LABEL_ROOT = args.bundle / 'annual_global_overlay_20261013T115331Z'
TEST_ROOT = args.bundle / 'etas_daily_test_20261021T022433Z'
ORIGINS_PATH = LABEL_ROOT / 'origins.npy'
TRAIN_LABELS_PATH = LABEL_ROOT / 'labels.npy'
TEST_LABELS_PATH = TEST_ROOT / 'LABELS.npy'
OUTPUT_PATH = args.output
for path in (ORIGINS_PATH, TRAIN_LABELS_PATH, TEST_LABELS_PATH):
    if not path.is_file(): parser.error(f'Missing bundle input: {path}')
if OUTPUT_PATH.exists(): parser.error(f'Output already exists: {OUTPUT_PATH}')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = y.reshape(-1).astype(np.int64)
    p = p.reshape(-1, 3).astype(np.float64)
    pred = p.argmax(axis=1)
    cm = np.zeros((3, 3), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    f1s = []
    for c in range(3):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
    tp = cm[2, 2]
    fp = cm[:, 2].sum() - tp
    fn = cm[2, :].sum() - tp
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1_m6 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    onehot = np.eye(3, dtype=np.float64)[y]
    return {
        "accuracy": float(np.mean(pred == y)),
        "task_macro_f1": float(np.mean(f1s)),
        "m_ge_6_precision": precision,
        "m_ge_6_recall": recall,
        "m_ge_6_f1": float(f1_m6),
        "m_ge_6_false_positive_region_days": int(fp),
        "m_ge_6_brier": float(np.mean((p[:, 2] - (y == 2)) ** 2)),
        "m_ge_6_average_precision": float(average_precision_score(y == 2, p[:, 2])),
        "multiclass_brier": float(np.mean(np.sum((p - onehot) ** 2, axis=1))),
        "confusion_matrix_true_rows_predicted_columns": cm.tolist(),
        "predicted_class_counts": np.bincount(pred, minlength=3).tolist(),
    }

origins = np.load(ORIGINS_PATH)
all_train_labels = np.load(TRAIN_LABELS_PATH)
train_mask = (origins >= np.datetime64("2004-01-10")) & (origins <= np.datetime64("2014-01-01"))
train4 = all_train_labels[train_mask]
if train4.shape != (3645, 110):
    raise RuntimeError(f"Unexpected training label shape {train4.shape}")
train = np.minimum(train4, 2).astype(np.int64)
class_totals = np.bincount(train.reshape(-1), minlength=3)
expected_totals = np.array([317567, 69760, 13623])
if not np.array_equal(class_totals, expected_totals):
    raise RuntimeError(f"Training class totals differ: {class_totals.tolist()}")
counts = np.stack([(train == c).sum(axis=0) for c in range(3)], axis=-1).astype(np.float64)
cell_probabilities = (counts + 1.0) / (train.shape[0] + 3.0)
test = np.load(TEST_LABELS_PATH).astype(np.int64)
if test.shape != (1468, 110) or not np.array_equal(np.bincount(test.ravel(), minlength=3), [131879, 26464, 3137]):
    raise RuntimeError("Frozen test labels do not match the manuscript's expected three-class support")
probabilities = np.broadcast_to(cell_probabilities[None, :, :], test.shape + (3,))

result = {
    "description": "Cellwise historical class-frequency climatology with symmetric add-one smoothing; parameters estimated only from training labels.",
    "training_origin_first": str(origins[train_mask][0]),
    "training_origin_last": str(origins[train_mask][-1]),
    "training_origins": int(train.shape[0]),
    "training_class_counts_merged_3class": class_totals.tolist(),
    "smoothing": "Add one count to each of the three classes in each cell.",
    "test_origins": int(test.shape[0]),
    "test_region_days": int(test.size),
    "test_class_counts": np.bincount(test.ravel(), minlength=3).tolist(),
    "input_sha256": {
        str(ORIGINS_PATH.name): sha256(ORIGINS_PATH),
        str(TRAIN_LABELS_PATH.name): sha256(TRAIN_LABELS_PATH),
        str(TEST_LABELS_PATH.name): sha256(TEST_LABELS_PATH),
    },
    "metrics": metrics(test, probabilities),
    "interpretation": "Exploratory baseline added after inspection of this fixed holdout; no parameters were selected using test outcomes.",
}
with OUTPUT_PATH.open("x", encoding="utf-8") as f:
    json.dump(result, f, indent=2, sort_keys=True)
    f.write("\n")
print(json.dumps(result["metrics"], indent=2, sort_keys=True))
print(f"Wrote {OUTPUT_PATH}")
