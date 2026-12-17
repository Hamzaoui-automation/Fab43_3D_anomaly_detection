"""Convert prototypes.pkl (torch tensors) to a plain NumPy .npz.

The few-shot prototypes were pickled as torch tensors, so unpickling them
imports torch -- which would drag the whole framework into the runtime just to
read 2x1024 floats. Re-saving as .npz makes method 1 genuinely torch-free.

    python tools/convert_prototypes.py
"""

from __future__ import annotations

import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
PKL = os.path.join(MODELS, "prototypes.pkl")
NPZ = os.path.join(MODELS, "prototypes.npz")


def main() -> int:
    with open(PKL, "rb") as f:
        proto = pickle.load(f)

    p = proto["prototypes"]
    prototypes = p.numpy() if hasattr(p, "numpy") else np.asarray(p)
    class_names = [str(c) for c in proto["class_names"]]
    di = proto["defect_idx"]
    defect_idx = int(di.item() if hasattr(di, "item") else di)

    np.savez(NPZ,
             prototypes=prototypes.astype(np.float32),
             class_names=np.array(class_names),
             defect_idx=np.int64(defect_idx))

    print(f"prototypes  : {prototypes.shape} {prototypes.dtype}")
    print(f"class_names : {class_names}")
    print(f"defect_idx  : {defect_idx} ({class_names[defect_idx]})")
    print(f"written     : {NPZ}")

    # verify the round trip
    z = np.load(NPZ, allow_pickle=False)
    assert np.array_equal(z["prototypes"], prototypes.astype(np.float32))
    assert list(z["class_names"]) == class_names
    assert int(z["defect_idx"]) == defect_idx
    print("verified    : round trip is exact")
    return 0


if __name__ == "__main__":
    sys.exit(main())
