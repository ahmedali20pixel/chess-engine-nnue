"""Encode the labelled positions with the extended features (770 piece-square +
material/side inputs plus the 12 handcrafted inputs of engine/features_ext.py) into
data/features_ext.npz for training/train_ext.py. Same train/val split policy as
training/prepare.py."""

from __future__ import annotations

import json
import time
from pathlib import Path

import chess
import numpy as np

from engine.features_ext import EXTENDED_COUNT, encode_features_extended

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
INPUTS = [
    DATA_DIR / "lichess_eval_subset.jsonl",
    DATA_DIR / "selfplay_subset.jsonl",
    DATA_DIR / "gm_subset.jsonl",
    DATA_DIR / "own_games_subset.jsonl",
]
OUTPUT = DATA_DIR / "features_ext.npz"
CP_CLIP = 1000.0


def main() -> None:
    lines: list[str] = []
    for path in INPUTS:
        if path.exists():
            lines.extend(line for line in path.read_text().splitlines() if line.strip())
            print(f"{path.name}: {len(lines):,} rows so far", flush=True)
    features = np.empty((len(lines), EXTENDED_COUNT), dtype=np.float32)
    targets = np.empty(len(lines), dtype=np.float32)
    started = time.monotonic()
    for i, line in enumerate(lines):
        record = json.loads(line)
        features[i] = encode_features_extended(chess.Board(record["fen"]))
        targets[i] = max(-CP_CLIP, min(CP_CLIP, float(record["cp"])))
        if (i + 1) % 100_000 == 0:
            elapsed = time.monotonic() - started
            print(f"encoded {i + 1:,} / {len(lines):,} ({elapsed:.0f}s)", flush=True)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(lines))
    val = max(1, len(lines) // 20)
    val_idx, train_idx = order[:val], order[val:]
    np.savez(
        OUTPUT,
        x_train=features[train_idx],
        y_train=targets[train_idx],
        x_val=features[val_idx],
        y_val=targets[val_idx],
    )
    print(f"wrote {OUTPUT}: {len(train_idx):,} train / {len(val_idx):,} val")


if __name__ == "__main__":
    main()
