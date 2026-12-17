"""
Convert the MobileNetV3-Large defect classifier (best_model.pt) to ONNX,
in a form that still supports EXACT Grad-CAM at runtime without PyTorch.

WHY THIS IS NOT A PLAIN EXPORT
------------------------------
Grad-CAM needs d(score)/d(activations). ONNX Runtime does inference only --
it has no autograd -- so a naive ONNX export kills method 2's explainability.

The trick: MobileNetV3's head is

    features (B,960,7,7) -> AdaptiveAvgPool -> flatten (B,960)
                         -> Linear(960,512) -> Hardswish -> Dropout -> Linear(512,4)

Because global average pooling is linear, the Grad-CAM weight for channel k is

    alpha_k = mean_ij d(score)/d(A_kij) = (1/HW) * d(score)/d(pooled_k)

and d(score)/d(pooled) can be back-propagated analytically through just two
Linear layers and one Hardswish -- a handful of NumPy matrix products.
The 1/HW factor is a constant that cancels when the CAM is normalised to [0,1].

So we export:
  * mobilenet_gradcam.onnx  -> two outputs: "logits" (B,4) and "features" (B,960,7,7)
  * mobilenet_head.npz      -> W1,b1,W2,b2 of the classifier head

and reconstruct Grad-CAM exactly, in NumPy, at ~zero cost.

USAGE
    python tools/convert_mobilenet_to_onnx.py
"""

import json
import os
import sys

# torch's ONNX exporter logs emoji; Windows consoles default to cp1252.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(HERE, "models")

PT_PATH     = os.path.join(MODELS, "mobilenet_cls.pt")
CFG_PATH    = os.path.join(MODELS, "mobilenet_config.json")
ONNX_PATH   = os.path.join(MODELS, "mobilenet_gradcam.onnx")
HEAD_PATH   = os.path.join(MODELS, "mobilenet_head.npz")
IMAGE_SIZE  = 224


class MobileNetGradCAMWrapper(nn.Module):
    """Returns (logits, feature_map) so Grad-CAM can be rebuilt outside the graph."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.features   = base.features
        self.avgpool    = base.avgpool
        self.classifier = base.classifier

    def forward(self, x):
        feats = self.features(x)                 # (B, 960, 7, 7)
        pooled = self.avgpool(feats)
        pooled = torch.flatten(pooled, 1)        # (B, 960)
        logits = self.classifier(pooled)         # (B, num_classes)
        return logits, feats


def build_model(num_classes: int) -> nn.Module:
    model = models.mobilenet_v3_large(weights=None)
    model.classifier = nn.Sequential(
        nn.Linear(960, 512),
        nn.Hardswish(),
        nn.Dropout(p=0.3),
        nn.Linear(512, num_classes),
    )
    state = torch.load(PT_PATH, map_location="cpu", weights_only=False)
    if isinstance(state, dict):
        state = state.get("state_dict", state.get("model_state_dict", state))
    model.load_state_dict(state)
    model.eval()
    return model


def main():
    with open(CFG_PATH) as f:
        cfg = json.load(f)
    num_classes = cfg["num_classes"]
    class_names = cfg["class_names"]
    print(f"MobileNetV3-Large  |  {num_classes} classes: {class_names}")

    base = build_model(num_classes)
    wrapper = MobileNetGradCAMWrapper(base).eval()

    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)

    print(f"Exporting -> {ONNX_PATH}")
    torch.onnx.export(
        wrapper,
        dummy,
        ONNX_PATH,
        input_names=["input"],
        output_names=["logits", "features"],
        opset_version=18,
        dynamic_axes={
            "input":    {0: "batch"},
            "logits":   {0: "batch"},
            "features": {0: "batch"},
        },
        do_constant_folding=True,
    )

    # ---- dump the classifier head so Grad-CAM can be differentiated in NumPy ----
    lin1: nn.Linear = base.classifier[0]
    lin2: nn.Linear = base.classifier[3]
    np.savez(
        HEAD_PATH,
        W1=lin1.weight.detach().numpy().astype(np.float32),   # (512, 960)
        b1=lin1.bias.detach().numpy().astype(np.float32),     # (512,)
        W2=lin2.weight.detach().numpy().astype(np.float32),   # (C, 512)
        b2=lin2.bias.detach().numpy().astype(np.float32),     # (C,)
        class_names=np.array(class_names),
    )
    print(f"Head weights -> {HEAD_PATH}")

    # torch's exporter spills weights into a sibling <name>.onnx.data file.
    # Fold them back in: a single self-contained .onnx cannot be half-copied,
    # which is exactly the kind of deployment break that fails silently.
    _inline_external_data(ONNX_PATH)

    # ---------------------------- verification ----------------------------
    print("\nVerifying ONNX vs PyTorch ...")
    import onnxruntime as ort

    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    x = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)

    with torch.no_grad():
        t_logits, t_feats = wrapper(x)
    o_logits, o_feats = sess.run(["logits", "features"], {"input": x.numpy()})

    dl = np.abs(t_logits.numpy() - o_logits).max()
    df = np.abs(t_feats.numpy() - o_feats).max()
    print(f"  max |logits diff|   = {dl:.3e}")
    print(f"  max |features diff| = {df:.3e}")

    # Grad-CAM equivalence: PyTorch autograd vs the NumPy analytic path
    head = np.load(HEAD_PATH, allow_pickle=True)
    cls_idx = int(np.argmax(o_logits[0]))

    cam_np = analytic_gradcam(o_feats, head, cls_idx)

    feats3 = wrapper.features(x.clone())
    feats3.retain_grad()
    pooled = torch.flatten(wrapper.avgpool(feats3), 1)
    out3 = wrapper.classifier(pooled)
    wrapper.zero_grad()
    out3[0, cls_idx].backward()
    alpha_t = feats3.grad.mean(dim=(2, 3)).detach().numpy()[0]
    A = feats3.detach().numpy()[0]
    cam_t = np.maximum((alpha_t[:, None, None] * A).sum(0), 0)
    cam_t = (cam_t - cam_t.min()) / (cam_t.max() - cam_t.min() + 1e-8)

    print(f"  max |Grad-CAM diff| = {np.abs(cam_t - cam_np).max():.3e}"
          f"   (analytic NumPy vs PyTorch autograd)")

    ok = dl < 1e-4 and df < 1e-4
    print("\n" + ("OK - ONNX export verified." if ok else "WARNING - large numeric drift, inspect above."))
    return 0 if ok else 1


def _inline_external_data(path: str) -> None:
    """Rewrite an ONNX file so all tensors live inside it, then drop the sidecar."""
    import onnx

    model = onnx.load(path)                       # pulls the external data in
    sidecar = path + ".data"
    onnx.save_model(model, path, save_as_external_data=False)
    if os.path.exists(sidecar):
        os.remove(sidecar)
        print(f"Inlined weights, removed {os.path.basename(sidecar)}")
    print(f"Self-contained model: {os.path.getsize(path) / 1e6:.1f} MB")


def analytic_gradcam(features: np.ndarray, head, class_idx: int) -> np.ndarray:
    """Exact Grad-CAM through avgpool -> Linear -> Hardswish -> Linear, in NumPy."""
    W1, b1, W2 = head["W1"], head["b1"], head["W2"]
    A = features[0]                          # (960, H, W)
    p = A.mean(axis=(1, 2))                  # global average pool
    z1 = W1 @ p + b1                         # (512,)
    dh = W2[class_idx]                       # d score / d hardswish(z1)
    # Hardswish'(x): 0 if x<-3, 1 if x>3, (2x+3)/6 otherwise
    dsw = np.where(z1 < -3, 0.0, np.where(z1 > 3, 1.0, (2 * z1 + 3) / 6.0))
    dz1 = dh * dsw
    dp = W1.T @ dz1                          # (960,) proportional to Grad-CAM alphas
    cam = np.maximum((dp[:, None, None] * A).sum(axis=0), 0)
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


if __name__ == "__main__":
    sys.exit(main())
