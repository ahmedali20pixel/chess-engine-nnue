"""Export the trained network's weights from weights/eval.onnx to weights/eval_weights.npz,
laid out for the numba forward pass in engine/nn_eval.py (first-layer weights transposed
so each input feature's column is contiguous). Dev-side only: needs the `onnx` package,
which the platform does not install -- run it as

    uv run --with onnx python -m training.export_weights

after every retrain/export, then run tests/test_nn_eval.py. The ONNX file stays in the
repo as the reference the test pins against; only the .npz is read at runtime.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parent.parent
ONNX_PATH = ROOT / "weights" / "eval.onnx"
NPZ_PATH = ROOT / "weights" / "eval_weights.npz"


def main() -> None:
    model = onnx.load(str(ONNX_PATH))
    tensors = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    np.savez(
        NPZ_PATH,
        w1t=np.ascontiguousarray(tensors["net.0.weight"].T.astype(np.float32)),
        b1=tensors["net.0.bias"].astype(np.float32),
        w2=np.ascontiguousarray(tensors["net.2.weight"].astype(np.float32)),
        b2=tensors["net.2.bias"].astype(np.float32),
        w3=np.ascontiguousarray(tensors["net.4.weight"][0].astype(np.float32)),
        b3=np.float32(tensors["net.4.bias"][0]),
    )
    print(f"wrote {NPZ_PATH} ({NPZ_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
