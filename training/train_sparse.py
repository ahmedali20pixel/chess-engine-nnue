"""Train the eval network from sparse inputs -- NNUE-style -- so millions of positions
fit in memory and an epoch is seconds, not minutes.

Each position is stored as up to 32 piece-square indices (uint16, plane*64+square),
the side-to-move flag and the material feature; the first layer is an EmbeddingBag
(sum of the occupied piece-square rows) plus two dense weights, which is exactly the
runtime's accumulator + side/material columns. Hidden size is a parameter. Output is
material + cap * tanh(net), as always.

Exports weights/<tag>_weights.npz in the runtime layout (w1t: 770 x H, rows 0..767 the
embedding rows, 768 the side-to-move weight, 769 the material weight; b1; w2 32 x H;
b2; w3; b3) plus an ONNX graph of the equivalent dense model for the pin test.

Usage: uv run python -m training.train_sparse --inputs data/lichess_eval_large.jsonl \\
           --hidden 256 --epochs 30 --tag lab256
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import chess
import numpy as np
import torch
from torch import nn

from engine.features import MATERIAL_SCALE

ROOT = Path(__file__).resolve().parent.parent
LAB_DIR = ROOT / "data" / "eval_lab"
CP_CLIP = 1000.0
MAX_PIECES = 32


def king_bucket(square: int, buckets: int) -> int:
    """Mover's king square -> bucket. 1: none. 4: file half x (back two ranks or not).
    8: file quarter x back-two-ranks. 16: 4 file groups x 4 rank groups."""
    file, rank = square % 8, square // 8
    if buckets == 1:
        return 0
    if buckets == 4:
        return (1 if file >= 4 else 0) * 2 + (1 if rank <= 1 else 0)
    if buckets == 8:
        return (file // 2) * 2 + (1 if rank <= 1 else 0)
    return (file // 2) * 4 + min(rank, 3)  # 16 buckets
_VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900}


def encode_sparse(
    paths: list[Path], limit: int | None, perspective: bool = False, buckets: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """indices (N x 32, uint16, padded with 768 = an all-zero row), dense (N x 2:
    side-to-move, material/1000), targets (N,), results (N, white win prob or NaN)."""
    lines: list[str] = []
    for path in paths:
        with path.open() as f:
            for line in f:
                if line.strip():
                    lines.append(line)
                if limit and len(lines) >= limit:
                    break
        if limit and len(lines) >= limit:
            break
    n = len(lines)
    pad = buckets * 768
    indices = np.full((n, MAX_PIECES), pad, dtype=np.int32)  # int32: 25M positions fit in RAM
    dense = np.zeros((n, 2), dtype=np.float32)
    targets = np.zeros(n, dtype=np.float32)
    results = np.full(n, np.nan, dtype=np.float32)
    started = time.monotonic()
    i = 0
    skipped = 0
    for line in lines:
        record = json.loads(line)
        board = chess.Board(record["fen"])
        if len(board.piece_map()) > MAX_PIECES or not board.is_valid():
            skipped += 1  # the Lichess dump contains a few impossible positions
            continue
        target_cp = float(record["cp"])
        result = float(record["result"]) if "result" in record else float("nan")
        if perspective and board.turn == chess.BLACK:
            # mover-relative net: show every position from the side to move
            board = board.mirror()
            target_cp = -target_cp
            result = 1.0 - result
        pieces = board.piece_map()
        material = 0
        king = board.king(chess.WHITE)
        assert king is not None
        base = king_bucket(king, buckets) * 768
        for k, (square, piece) in enumerate(pieces.items()):
            plane = (0 if piece.color == chess.WHITE else 6) + piece.piece_type - 1
            indices[i, k] = base + plane * 64 + square
            value = _VALUE.get(piece.piece_type, 0)
            material += value if piece.color == chess.WHITE else -value
        dense[i, 0] = 1.0 if board.turn == chess.WHITE else 0.0
        dense[i, 1] = material / MATERIAL_SCALE
        targets[i] = max(-CP_CLIP, min(CP_CLIP, target_cp))
        results[i] = result
        i += 1
        if i % 250_000 == 0:
            print(f"encoded {i:,}/{n:,} ({time.monotonic() - started:.0f}s)", flush=True)
    print(f"skipped {skipped:,} invalid positions", flush=True)
    return indices[:i], dense[:i], targets[:i], results[:i]


class SparseEvalNet(nn.Module):
    def __init__(self, hidden: int, cap: float, hidden2: int = 32, buckets: int = 1) -> None:
        super().__init__()
        self.hidden = hidden
        self.cap = cap
        self.buckets = buckets
        rows = buckets * 768
        self.embed = nn.EmbeddingBag(rows + 1, hidden, mode="sum", padding_idx=rows)
        self.dense_in = nn.Linear(2, hidden)  # side-to-move and material columns + b1
        self.l2 = nn.Linear(hidden, hidden2)
        self.l3 = nn.Linear(hidden2, 1)

    def forward(self, indices: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.embed(indices) + self.dense_in(dense))
        out = self.l3(torch.relu(self.l2(h)))
        material = dense[:, 1:2] * MATERIAL_SCALE
        return material + self.cap * torch.tanh(out)


def train(args: argparse.Namespace) -> tuple[SparseEvalNet, dict[str, float]]:
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    indices, dense, targets, results = encode_sparse(
        [Path(p) for p in args.inputs], args.limit, args.perspective, args.king_buckets
    )
    n = len(targets)
    rng = np.random.default_rng(0)
    order = rng.permutation(n)
    val = max(1, n // 40)
    vi, ti = order[:val], order[val:]
    xi_t, xd_t = torch.from_numpy(indices[ti]), torch.from_numpy(dense[ti])
    y_t = torch.from_numpy(targets[ti]).unsqueeze(1)
    r_t = torch.from_numpy(results[ti]).unsqueeze(1)
    xi_v, xd_v = torch.from_numpy(indices[vi]), torch.from_numpy(dense[vi])
    y_v = torch.from_numpy(targets[vi]).unsqueeze(1)
    print(f"{len(ti):,} train / {len(vi):,} val, hidden {args.hidden}, cap {args.cap}", flush=True)
    model = SparseEvalNet(args.hidden, args.cap, args.hidden2, args.king_buckets)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    mse = nn.MSELoss()

    def loss_fn(
        pred: torch.Tensor, target: torch.Tensor, result: torch.Tensor | None = None
    ) -> torch.Tensor:
        if args.wdl_scale > 0:
            pred = torch.sigmoid(pred / args.wdl_scale)
            target = torch.sigmoid(target / args.wdl_scale)
            if args.result_weight > 0 and result is not None:
                # blend the oracle's win probability with the game's actual result
                have = ~torch.isnan(result)
                weight = args.result_weight
                blended = (1 - weight) * target + weight * torch.nan_to_num(result)
                target = torch.where(have, blended, target)
        value: torch.Tensor = mse(pred, target)
        return value

    best = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    stats: dict[str, float] = {}
    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        model.train()
        perm = torch.randperm(len(ti))
        total = 0.0
        for start in range(0, len(ti), args.batch_size):
            idx = perm[start : start + args.batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(xi_t[idx], xd_t[idx]), y_t[idx], r_t[idx])
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            total += loss.item() * len(idx)
        scheduler.step()
        model.eval()
        with torch.no_grad():
            chunks = [
                model(xi_v[s : s + 65536], xd_v[s : s + 65536]) for s in range(0, len(vi), 65536)
            ]
            pred = torch.cat(chunks)
            val_loss = loss_fn(pred, y_v).item()
            mae = (pred - y_v).abs().mean().item()
            sign = float(((pred > 0) == (y_v > 0)).float().mean())
        marker = ""
        if val_loss < best:
            best = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            stats = {"val_mae": mae, "sign": sign, "epoch": epoch}
            marker = " *"
        print(
            f"epoch {epoch:3d}/{args.epochs} train={total / len(ti):8.1f} val={val_loss:8.1f} "
            f"mae={mae:6.1f} sign={sign:.3f} ({time.monotonic() - started:.0f}s){marker}",
            flush=True,
        )
    model.load_state_dict(best_state)
    return model, stats


def export(model: SparseEvalNet, tag: str, perspective: bool = False) -> None:
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    rows = model.buckets * 768
    embed = model.embed.weight.detach().numpy()[:rows]  # rows x H
    dense_w = model.dense_in.weight.detach().numpy()  # H x 2
    b1 = model.dense_in.bias.detach().numpy()
    # Bucketed nets carry the first-layer bias as a final row so the runtime can
    # rebuild an accumulator from the weight table alone (king moves change the bucket).
    extra = 3 if model.buckets > 1 else 2
    w1t = np.zeros((rows + extra, model.hidden), dtype=np.float32)
    w1t[:rows] = embed
    w1t[rows] = dense_w[:, 0]
    w1t[rows + 1] = dense_w[:, 1]
    if model.buckets > 1:
        w1t[rows + 2] = b1
    np.savez(
        LAB_DIR / f"{tag}_weights.npz",
        w1t=np.ascontiguousarray(w1t.astype(np.float32)),
        b1=b1.astype(np.float32),
        w2=np.ascontiguousarray(model.l2.weight.detach().numpy().astype(np.float32)),
        b2=model.l2.bias.detach().numpy().astype(np.float32),
        w3=np.ascontiguousarray(model.l3.weight.detach().numpy()[0].astype(np.float32)),
        b3=np.float32(model.l3.bias.detach().numpy()[0]),
        cap=np.float32(model.cap),
        perspective=np.int64(1 if perspective else 0),
        king_buckets=np.int64(model.buckets),
    )
    print(f"wrote {LAB_DIR / f'{tag}_weights.npz'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", nargs="+", default=[str(ROOT / "data" / "lichess_eval_subset.jsonl")]
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--hidden2", type=int, default=32, help="second-layer width")
    parser.add_argument("--cap", type=float, default=200.0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 8))
    parser.add_argument("--tag", type=str, default="lab")
    parser.add_argument(
        "--king-buckets", type=int, default=1,
        help="with --perspective: piece-square row copies selected by the mover's king (1/4/8/16)",
    )
    parser.add_argument(
        "--perspective", action="store_true",
        help="mover-relative net: mirror black-to-move positions (runtime keeps two views)",
    )
    parser.add_argument(
        "--result-weight", type=float, default=0.0,
        help="with --wdl-scale: weight of the game result in the target (0 = oracle only)",
    )
    parser.add_argument(
        "--wdl-scale", type=float, default=0.0,
        help="if > 0, train on win probability sigmoid(cp / scale) instead of centipawn MSE",
    )
    args = parser.parse_args()
    model, stats = train(args)
    print("best:", stats)
    export(model, args.tag, args.perspective)


if __name__ == "__main__":
    main()
