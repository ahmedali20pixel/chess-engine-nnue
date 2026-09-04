"""Train the eval network and export it to ONNX -- the form that actually ships, since
the platform gives onnxruntime a faster, lighter startup than torch for a net this size.

Small on purpose: a single forward pass runs at every leaf and quiescence node during
search, on one CPU core, so it has to be cheap. 769 -> 256 -> 32 -> 1 is a few hundred
thousand FLOPs a call.

Usage: uv run python -m training.train [--epochs 12] [--batch-size 4096]
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from engine.features import FEATURE_COUNT, MATERIAL_INDEX, MATERIAL_SCALE

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FEATURES = DATA_DIR / "features.npz"
WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"
ONNX_PATH = WEIGHTS_DIR / "eval.onnx"


CORRECTION_CAP_CP = 200.0


class EvalNet(nn.Module):
    """output = raw material balance + a bounded, learned positional correction.

    Summing 64 one-hot positions per piece type into a running material total is exactly
    the kind of arithmetic gradient descent is slow to discover on its own -- an earlier
    version that let the network find this itself ended up 5x underweighting material
    (verified by probing the exported model directly: a 1800cp material swing only moved
    its output by ~350cp) and the search happily hung pieces as a result.

    Wiring material in as a direct baseline was the first fix, but an unbounded
    correction term learned to partially fight it anyway: real games rarely reach a
    position where one side is simply up a piece with no compensation (players who blunder
    a piece for free usually aren't in this dataset's mostly-competent games), so the
    correction learned to discount big material swings as "probably has compensation" --
    exactly backwards against an opponent who really did just hang a rook. Capping the
    correction with tanh means it can express meaningful positional judgement near
    equality, but can never subtract more than CORRECTION_CAP_CP from a material
    advantage, so a real material swing always wins out.
    """

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEATURE_COUNT, 256),
            nn.ReLU(),
            nn.Linear(256, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        material = x[:, MATERIAL_INDEX : MATERIAL_INDEX + 1] * MATERIAL_SCALE
        correction = CORRECTION_CAP_CP * torch.tanh(self.net(x))
        return material + correction


def train(epochs: int, batch_size: int, lr: float) -> EvalNet:
    torch.set_num_threads(os.cpu_count() or 1)
    torch.manual_seed(0)  # fixed so re-runs are comparable, not just a different init roll
    data = np.load(FEATURES)
    x_train = torch.from_numpy(data["x_train"])
    y_train = torch.from_numpy(data["y_train"]).unsqueeze(1)
    x_val = torch.from_numpy(data["x_val"])
    y_val = torch.from_numpy(data["y_val"]).unsqueeze(1)
    print(f"{len(x_train):,} train / {len(x_val):,} val rows")

    model = EvalNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.MSELoss()
    mae_fn = nn.L1Loss()

    best_val = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    for epoch in range(1, epochs + 1):
        started = time.monotonic()
        model.train()
        permutation = torch.randperm(len(x_train))
        total_loss = 0.0
        for start in range(0, len(x_train), batch_size):
            idx = permutation[start : start + batch_size]
            optimizer.zero_grad()
            prediction = model(x_train[idx])
            loss = loss_fn(prediction, y_train[idx])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        train_loss = total_loss / len(x_train)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_prediction = model(x_val)
            val_loss = loss_fn(val_prediction, y_val).item()
            val_mae = mae_fn(val_prediction, y_val).item()
        elapsed = time.monotonic() - started
        marker = ""
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            marker = " *"
        print(
            f"epoch {epoch:3d}/{epochs}  train_loss={train_loss:8.1f}  "
            f"val_loss={val_loss:8.1f}  val_mae={val_mae:6.1f}cp  "
            f"({elapsed:.1f}s){marker}"
        )

    model.load_state_dict(best_state)
    return model


def export_and_verify(model: EvalNet) -> None:
    WEIGHTS_DIR.mkdir(exist_ok=True)
    model.eval()
    dummy = torch.zeros(1, FEATURE_COUNT)
    torch.onnx.export(
        model,
        dummy,
        str(ONNX_PATH),
        input_names=["features"],
        output_names=["value"],
        dynamic_axes={"features": {0: "batch"}, "value": {0: "batch"}},
        opset_version=17,
        # The default dynamo-based exporter needs onnxscript, which isn't one of the
        # five packages the platform preinstalls. The legacy TorchScript exporter needs
        # only torch itself, matching what training can actually rely on shipping with.
        dynamo=False,
    )
    size_kb = ONNX_PATH.stat().st_size / 1024
    print(f"exported {ONNX_PATH} ({size_kb:.0f} KB)")

    data = np.load(FEATURES)
    sample = data["x_val"][:64]
    with torch.no_grad():
        torch_out = model(torch.from_numpy(sample)).numpy()

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    (onnx_out,) = session.run(None, {"features": sample})
    max_diff = float(np.abs(torch_out - onnx_out).max())
    print(f"torch vs onnxruntime max abs diff over 64 val samples: {max_diff:.6f}")
    if max_diff > 1e-3:
        raise SystemExit("onnx export does not match the torch model; not shipping it")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    arguments = parser.parse_args()

    model = train(arguments.epochs, arguments.batch_size, arguments.lr)
    export_and_verify(model)


if __name__ == "__main__":
    main()
