"""Export the trained checkpoint to ONNX and prove it gives the same answers as PyTorch.

Writes models/classifier.onnx + models/classifier.json (classes, input size, version, onnx_sha256).

Two parity checks:
1. random tensors: the ONNX graph computes the same function as the torch model;
2. real test images (if a manifest is given): the full run-time path
   (file -> OpenCV -> preprocess -> OnnxClassifier) agrees with torch, and its latency.
"""

from __future__ import annotations

import json
import logging
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from ..classifier import OnnxClassifier, file_sha256, metadata_path
from ..io_utils import imread
from ..preprocess import to_model_input
from .prepare import read_manifest, resolve
from .train import load_checkpoint

log = logging.getLogger(__name__)


def check_parity_on_images(
    model: torch.nn.Module,
    onnx_path: Path,
    manifest: Path,
    providers: tuple[str, ...] = ("CPUExecutionProvider",),
    split: str = "test",
    max_images: int = 300,
) -> dict:
    """Run torch and the run-time OnnxClassifier on the same real images and compare."""
    rows = read_manifest(manifest, split)[:max_images]
    if not rows:
        raise ValueError(f"split '{split}' is empty in {manifest}")
    clf = OnnxClassifier(onnx_path, providers)
    agree, max_diff, latency_ms = 0, 0.0, []
    for row in rows:
        img = imread(resolve(row["path"]))
        if img is None:
            raise OSError(f"cannot read {row['path']}")
        with torch.no_grad():
            x = torch.from_numpy(to_model_input(img, clf.input_size))
            ref = torch.softmax(model(x), 1).numpy()[0]
        t0 = time.perf_counter()
        probs = clf.predict(img)
        latency_ms.append((time.perf_counter() - t0) * 1000)
        got = np.array([probs[c] for c in clf.classes])
        agree += int(got.argmax() == ref.argmax())
        max_diff = max(max_diff, float(np.abs(got - ref).max()))
    lat = np.array(latency_ms[min(5, len(latency_ms) - 1) :])  # skip warm-up runs
    result = {
        "n_images": len(rows),
        "agree": agree,
        "max_prob_diff": max_diff,
        "latency_ms_median": float(np.median(lat)),
        "latency_ms_p95": float(np.percentile(lat, 95)),
        "providers": list(clf.providers),
    }
    log.info(
        "image parity (%s): %d/%d same label, max |dprob| %.2e, latency median %.1f ms "
        "p95 %.1f ms [%s]",
        split,
        agree,
        len(rows),
        max_diff,
        result["latency_ms_median"],
        result["latency_ms_p95"],
        ", ".join(clf.providers),
    )
    return result


def export_onnx(
    checkpoint: Path,
    out_path: Path,
    opset: int = 17,
    manifest: Path | None = None,
    providers: tuple[str, ...] = ("CPUExecutionProvider",),
) -> Path:
    model, ckpt = load_checkpoint(checkpoint, "cpu")
    size = int(ckpt["input_size"])
    dummy = torch.randn(1, 3, size, size)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _export(dynamo: bool) -> None:
        torch.onnx.export(
            model,
            (dummy,),
            str(out_path),
            input_names=["image"],
            output_names=["logits"],
            opset_version=opset,
            dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
            dynamo=dynamo,
        )

    try:
        # Classic exporter: no extra packages needed and stable for CNNs.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            _export(dynamo=False)
    except Exception as e:  # future torch versions may remove it
        log.warning("classic ONNX export failed (%s), trying the new exporter", e)
        _export(dynamo=True)

    version = f"{ckpt['arch']}-{datetime.now():%Y%m%d-%H%M}"
    meta = {
        "classes": ckpt["classes"],
        "input_size": size,
        "version": version,
        "arch": ckpt["arch"],
        "val_acc": ckpt.get("val_acc"),
        "opset": opset,
        "onnx_sha256": file_sha256(out_path),
    }
    metadata_path(out_path).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        x = torch.randn(2, 3, size, size)
        ref = model(x).detach().numpy()
        got = sess.run(None, {"image": x.numpy()})[0]
        diff = float(np.abs(ref - got).max())
        log.info("onnx check: max |torch - onnx| = %.2e", diff)
        if diff > 1e-3:
            raise RuntimeError(f"ONNX output differs from torch by {diff}")
    except ImportError:
        log.warning("onnxruntime not installed - skipped the parity check")
        return out_path

    if manifest is not None and manifest.exists():
        parity = check_parity_on_images(model, out_path, manifest, providers)
        meta["parity"] = parity
        metadata_path(out_path).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if parity["agree"] != parity["n_images"]:
            raise RuntimeError(
                f"ONNX disagrees with torch on {parity['n_images'] - parity['agree']} images"
            )

    log.info("exported %s (%s)", out_path, version)
    return out_path
