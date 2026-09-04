"""Train the extended eval network (782 inputs: the 770 of training/train.py plus the
12 handcrafted inputs of engine/features_ext.py) and export it to weights/eval_ext.onnx
and weights/eval_ext_weights.npz (first-layer weights transposed, feature-major, for
the runtime's accumulator + numba forward). Same architecture, loss and schedule as
train.py so the only variable is the input set; CORRECTION_CAP_CP is a parameter so
the "net cancels a pawn" behaviour can be trained down instead of scaled down at
runtime.

Usage: uv run python -m training.train_ext [--epochs 12] [--cap 200]
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from engine.features import MATERIAL_INDEX, MATERIAL_SCALE
from engine.features_ext import EXTENDED_COUNT

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FEATURES = DATA_DIR / "features_ext.npz"
WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"
LAB_DIR = DATA_DIR / "eval_lab"
ONNX_PATH = LAB_DIR / "eval_ext.onnx"
NPZ_PATH = LAB_DIR / "eval_ext_weights.npz"


class EvalNetExt(nn.Module):
    def __init__(self, cap: float, inputs: int = EXTENDED_COUNT) -> None:
        super().__init__()
        self.cap = cap
        self.inputs = inputs
        self.net = nn.Sequential(
            nn.Linear(inputs, 256),
            nn.ReLU(),
            nn.Linear(256, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        material = x[:, MATERIAL_INDEX : MATERIAL_INDEX + 1] * MATERIAL_SCALE
        return material + self.cap * torch.tanh(self.net(x))


def train(
    epochs: int, batch_size: int, lr: float, cap: float, threads: int, inputs: int
) -> EvalNetExt:
    """inputs=770 trains the base architecture on the same split -- the control."""
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    data = np.load(FEATURES)
    x_train = torch.from_numpy(np.ascontiguousarray(data["x_train"][:, :inputs]))
    y_train = torch.from_numpy(data["y_train"]).unsqueeze(1)
    x_val = torch.from_numpy(np.ascontiguousarray(data["x_val"][:, :inputs]))
    y_val = torch.from_numpy(data["y_val"]).unsqueeze(1)
    print(
        f"{len(x_train):,} train / {len(x_val):,} val rows, cap {cap}, inputs {inputs}",
        flush=True,
    )

    model = EvalNetExt(cap, inputs)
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
        total = 0.0
        for start in range(0, len(x_train), batch_size):
            idx = permutation[start : start + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(x_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        scheduler.step()
        model.eval()
        with torch.no_grad():
            prediction = model(x_val)
            val_loss = loss_fn(prediction, y_val).item()
            val_mae = mae_fn(prediction, y_val).item()
            sign = float(((prediction > 0) == (y_val > 0)).float().mean())
        marker = ""
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            marker = " *"
        print(
            f"epoch {epoch:3d}/{epochs} train_loss={total / len(x_train):8.1f} "
            f"val_loss={val_loss:8.1f} val_mae={val_mae:6.1f}cp sign={sign:.3f} "
            f"({time.monotonic() - started:.0f}s){marker}",
            flush=True,
        )
    model.load_state_dict(best_state)
    return model


def export(model: EvalNetExt, onnx_path: Path = ONNX_PATH, npz_path: Path = NPZ_PATH) -> None:
    LAB_DIR.mkdir(exist_ok=True)
    model.eval()
    dummy = torch.zeros(1, model.inputs)
    torch.onnx.export(
        model, dummy, str(onnx_path), input_names=["features"], output_names=["value"],
        dynamic_axes={"features": {0: "batch"}, "value": {0: "batch"}}, opset_version=17,
        dynamo=False,
    )
    data = np.load(FEATURES)
    sample = np.ascontiguousarray(data["x_val"][:64, : model.inputs])
    with torch.no_grad():
        torch_out = model(torch.from_numpy(sample)).numpy()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    (onnx_out,) = session.run(None, {"features": sample})
    max_diff = float(np.abs(torch_out - onnx_out).max())
    print(f"exported {onnx_path}; torch vs onnx max diff {max_diff:.6f}")
    if max_diff > 1e-3:
        raise SystemExit("onnx export does not match the torch model")
    layers = [m for m in model.net if isinstance(m, nn.Linear)]
    np.savez(
        npz_path,
        w1t=np.ascontiguousarray(layers[0].weight.detach().numpy().T.astype(np.float32)),
        b1=layers[0].bias.detach().numpy().astype(np.float32),
        w2=np.ascontiguousarray(layers[1].weight.detach().numpy().astype(np.float32)),
        b2=layers[1].bias.detach().numpy().astype(np.float32),
        w3=np.ascontiguousarray(layers[2].weight.detach().numpy()[0].astype(np.float32)),
        b3=np.float32(layers[2].bias.detach().numpy()[0]),
        cap=np.float32(model.cap),
    )
    print(f"wrote {npz_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--cap", type=float, default=200.0)
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 8))
    parser.add_argument("--inputs", type=int, default=EXTENDED_COUNT, choices=(770, EXTENDED_COUNT))
    parser.add_argument("--tag", type=str, default="")
    arguments = parser.parse_args()
    model = train(
        arguments.epochs, arguments.batch_size, arguments.lr, arguments.cap,
        arguments.threads, arguments.inputs,
    )
    suffix = arguments.tag
    export(
        model,
        LAB_DIR / f"eval_ext{suffix}.onnx",
        LAB_DIR / f"eval_ext{suffix}_weights.npz",
    )


if __name__ == "__main__":
    main()
