
import csv
import random
import urllib.request

from .config import ROOT

URL = "https://raw.githubusercontent.com/PolyAI/task-specific-datasets/master/banking_data/{}.csv"
CACHE = ROOT / "data"


def _read(split: str) -> list[dict]:
    path = CACHE / f"{split}.csv"
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL.format(split), path)
    with path.open(encoding="utf-8") as f:
        return [{"text": r["text"], "label": r["category"]} for r in csv.DictReader(f)]


def load_splits(n_train: int, n_val: int, n_test: int, seed: int = 0) -> dict:
    """train/val come from the official train split (disjoint); test from the official test split."""
    rng = random.Random(seed)
    train, test = _read("train"), _read("test")
    labels = sorted({r["label"] for r in train})

    # stratified val (Pareto set): round-robin over classes
    by_label = {l: [r for r in train if r["label"] == l] for l in labels}
    for rows in by_label.values():
        rng.shuffle(rows)
    val, i = [], 0
    while len(val) < n_val:
        val += [rows[i] for rows in by_label.values() if i < len(rows)][: n_val - len(val)]
        i += 1
    val_ids = {id(r) for r in val}
    rest = [r for r in train if id(r) not in val_ids]
    rng.shuffle(rest)
    rng.shuffle(test)
    return {"train": rest[:n_train], "val": val, "test": test[:n_test], "labels": labels}
