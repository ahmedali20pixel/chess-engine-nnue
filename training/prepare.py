"""Encode data/lichess_eval_subset.jsonl into arrays for training.

Uses engine/features.py -- the exact same encoder engine/eval.py calls at runtime -- so
there is no way for training and inference to see a position differently.

Usage: uv run python -m training.prepare [--val-fraction 0.05]
"""

import argparse
import json
from pathlib import Path

import chess
import numpy as np

from engine.features import FEATURE_COUNT, encode_features

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
INPUTS = [
    DATA_DIR / "lichess_eval_subset.jsonl",
    DATA_DIR / "selfplay_subset.jsonl",
    DATA_DIR / "gm_subset.jsonl",
]
OUTPUT = DATA_DIR / "features.npz"


def load(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    lines = [line for path in paths if path.exists() for line in path.read_text().splitlines()]
    features = np.empty((len(lines), FEATURE_COUNT), dtype=np.float32)
    targets = np.empty(len(lines), dtype=np.float32)
    for i, line in enumerate(lines):
        record = json.loads(line)
        features[i] = encode_features(chess.Board(record["fen"]))
        targets[i] = record["cp"]
        if (i + 1) % 100_000 == 0:
            print(f"encoded {i + 1:,} / {len(lines):,}", flush=True)
    return features, targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()

    print(f"loading {[str(p) for p in INPUTS if p.exists()]}")
    features, targets = load(INPUTS)

    rng = np.random.default_rng(arguments.seed)
    order = rng.permutation(len(features))
    split = int(len(features) * (1 - arguments.val_fraction))
    train_idx, val_idx = order[:split], order[split:]

    np.savez(
        OUTPUT,
        x_train=features[train_idx],
        y_train=targets[train_idx],
        x_val=features[val_idx],
        y_val=targets[val_idx],
    )
    print(f"{len(train_idx):,} train / {len(val_idx):,} val -> {OUTPUT}")


if __name__ == "__main__":
    main()
