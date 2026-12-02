"""Transfer learning in two phases (works on MPS, CUDA or CPU):

1. warm-up: backbone frozen, only the new head learns (fast, stable with little data)
2. fine-tune: whole network, smaller learning rate for the backbone, cosine schedule

Class weights balance the loss when classes have different photo counts.
The best epoch on the validation split is saved as models/classifier.pt with its metadata.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..config import load_config
from ..platform import best_torch_device, default_num_workers
from .data import ManifestDataset
from .models import backbone_parameters, build_model, head_parameters

log = logging.getLogger(__name__)


@dataclass
class TrainArgs:
    manifest: Path
    out_dir: Path
    epochs: int = 15
    warmup_epochs: int = 3
    batch_size: int = 32
    lr: float = 1e-3
    arch: str = "mobilenet_v3_large"
    pretrained: bool = True
    input_size: int = 224
    seed: int = 42
    patience: int = 7
    augment: str = "hands"
    clutter_dirs: tuple[Path, ...] = ()


def _run_epoch(
    model, loader, device, loss_fn, optimizer=None, freeze_backbone_bn: bool = False
) -> tuple[float, float]:
    train = optimizer is not None
    model.train(train)
    if train and freeze_backbone_bn:
        model.get_submodule("features").eval()  # frozen backbone: keep BN statistics
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
    return loss_sum / total, correct / total


def train(args: TrainArgs) -> Path:
    torch.manual_seed(args.seed)
    classes = load_config().classes
    device = best_torch_device()
    log.info(
        "device: %s, arch: %s, augment: %s, classes: %s", device, args.arch, args.augment, classes
    )
    clutter = [
        p
        for d in args.clutter_dirs
        if d.is_dir()
        for p in sorted(d.iterdir())
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    ]
    if args.augment == "hands":
        log.info(
            "clutter backgrounds: %d images from %d folder(s)", len(clutter), len(args.clutter_dirs)
        )

    train_ds = ManifestDataset(
        args.manifest,
        "train",
        classes,
        args.input_size,
        train=True,
        augment=args.augment,
        clutter=clutter,
    )
    val_ds = ManifestDataset(args.manifest, "val", classes, args.input_size, train=False)
    nw = default_num_workers()
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw)

    counts = np.bincount(train_ds.labels(), minlength=len(classes)).astype(np.float32)
    weights = torch.tensor(
        counts.sum() / (len(classes) * np.maximum(counts, 1)), dtype=torch.float32, device=device
    )
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)

    model = build_model(args.arch, len(classes), args.pretrained).to(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / "classifier.pt"
    history, best_acc, bad_epochs = [], -1.0, 0
    sched: torch.optim.lr_scheduler.LRScheduler | None = None

    for p in backbone_parameters(model):
        p.requires_grad = False
    opt = torch.optim.AdamW(head_parameters(model), lr=args.lr, weight_decay=1e-4)

    for epoch in range(1, args.epochs + 1):
        if epoch == args.warmup_epochs + 1:
            for p in backbone_parameters(model):
                p.requires_grad = True
            opt = torch.optim.AdamW(
                [
                    {"params": backbone_parameters(model), "lr": args.lr * 0.1},
                    {"params": head_parameters(model), "lr": args.lr},
                ],
                weight_decay=1e-4,
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, args.epochs - args.warmup_epochs)
            )
            bad_epochs = 0  # patience counts only in the fine-tune phase
        t0 = time.time()
        tr_loss, tr_acc = _run_epoch(
            model, train_dl, device, loss_fn, opt, freeze_backbone_bn=epoch <= args.warmup_epochs
        )
        va_loss, va_acc = _run_epoch(model, val_dl, device, loss_fn)
        if sched is not None:
            sched.step()
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "val_loss": va_loss,
                "val_acc": va_acc,
            }
        )
        log.info(
            "epoch %2d  train %.3f/%.3f  val %.3f/%.3f  (%.0fs)",
            epoch,
            tr_loss,
            tr_acc,
            va_loss,
            va_acc,
            time.time() - t0,
        )

        if va_acc > best_acc:
            best_acc, bad_epochs = va_acc, 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "arch": args.arch,
                    "classes": list(classes),
                    "input_size": args.input_size,
                    "val_acc": va_acc,
                    "epoch": epoch,
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience and epoch > args.warmup_epochs:
                log.info("early stop: no val improvement for %d epochs", args.patience)
                break

    meta = {
        "best_val_acc": best_acc,
        "args": {k: str(v) for k, v in asdict(args).items()},
        "device": device,
        "history": history,
    }
    (args.out_dir / "train_history.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("best val acc %.3f -> %s", best_acc, ckpt_path)
    return ckpt_path


def load_checkpoint(path: Path, device: str = "cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
