"""One command, many sub-commands. Same on Windows and macOS:

    smartbin doctor            check Python, libraries, device, cameras
    smartbin cameras           list working camera indices
    smartbin preview           live view with ROI box and privacy status
    smartbin capture           collect labelled dataset photos
    smartbin prepare           build train/val/test split manifest
    smartbin train             train the classifier
    smartbin evaluate          accuracy, per-class report, confusion matrix
    smartbin export            export to ONNX (+ check against torch)
    smartbin classify PATH     label still photos (files or folders), no camera / trigger
    smartbin run               live sorting: camera -> result JSON

`python -m smartbin_vision <command>` works too.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import platform as pyplatform
import sys
from dataclasses import replace
from pathlib import Path

from . import __version__
from .config import PROJECT_ROOT, load_config


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _cfg(args):
    cfg = load_config(args.config)
    if getattr(args, "camera", None) is not None:
        cfg = replace(cfg, camera=replace(cfg.camera, index=args.camera))
    return cfg


# ---------------------------------------------------------------- commands
def cmd_doctor(args) -> int:
    print(f"smartbin-vision {__version__}")
    print(f"python   {sys.version.split()[0]} on {pyplatform.system()} {pyplatform.machine()}")
    ok = True
    for mod, extra in [
        ("cv2", "core"),
        ("numpy", "core"),
        ("yaml", "core"),
        ("onnxruntime", "infer"),
        ("torch", "train"),
        ("torchvision", "train"),
        ("sklearn", "train"),
        ("matplotlib", "train"),
        ("onnx", "train"),
    ]:
        try:
            m = importlib.import_module(mod)
            print(f"  [ok]      {mod:12s} {getattr(m, '__version__', '')}")
        except ImportError:
            print(f'  [missing] {mod:12s} -> pip install -e ".[{extra}]"')
            ok = ok and extra != "core"
    try:
        from .platform import best_torch_device

        print(f"torch device: {best_torch_device()}")
    except ImportError:
        pass
    from .privacy import FaceGuard

    try:
        guard = FaceGuard.from_config(load_config(args.config))
        if guard.enabled:
            print(f"face guard: ok ({guard.detector}, scope {guard.scope})")
        else:
            print("face guard: OFF in config (privacy.face_guard: false) - KVKK check disabled")
    except RuntimeError as e:
        print(f"face guard: FAILED - {e}")
        ok = False
    cfg = load_config(args.config)
    model = PROJECT_ROOT / cfg.model.path
    print(f"model: {'found' if model.exists() else 'not trained yet'} ({model})")
    return 0 if ok else 1


def cmd_cameras(args) -> int:
    from .camera import list_cameras

    found = list_cameras()
    print("working camera indices:", found or "none")
    return 0 if found else 1


def cmd_preview(args) -> int:
    import cv2

    from .camera import OpenCVCamera
    from .privacy import FaceGuard

    cfg = _cfg(args)
    guard = FaceGuard.from_config(cfg)
    with OpenCVCamera(cfg.camera) as cam:
        while True:
            frame = cam.read()
            if frame is None:
                break
            view = frame.copy()
            h, w = view.shape[:2]
            x, y, rw, rh = cfg.roi
            face = guard.contains_face(frame)
            color = (0, 0, 255) if face else (0, 255, 0)
            cv2.rectangle(
                view, (int(x * w), int(y * h)), (int((x + rw) * w), int((y + rh) * h)), color, 2
            )
            # Detected faces: red if they block the ROI, orange if outside it (allowed).
            for fx, fy, fw, fh in guard.last_faces:
                cv2.rectangle(
                    view,
                    (int(fx), int(fy)),
                    (int(fx + fw), int(fy + fh)),
                    (0, 0, 255) if face else (0, 165, 255),
                    2,
                )
            if face:
                status = "FACE in ROI - frame dropped"
            elif guard.last_faces:
                status = "face outside ROI - ok  (q = quit)"
            else:
                status = "ROI ok  (q = quit)"
            cv2.putText(
                view,
                status,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )
            cv2.imshow("smartbin preview", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cv2.destroyAllWindows()
    return 0


def cmd_capture(args) -> int:
    from .capture import run_capture

    counts = run_capture(_cfg(args), Path(args.out))
    print("final counts:", counts)
    return 0


def cmd_prepare(args) -> int:
    from .training.prepare import prepare

    prepare(
        [Path(p) for p in args.sources],
        Path(args.out),
        load_config(args.config).classes,
        seed=args.seed,
    )
    return 0


def cmd_train(args) -> int:
    from .training.train import TrainArgs, train

    train(
        TrainArgs(
            manifest=Path(args.manifest),
            out_dir=Path(args.out),
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            arch=args.arch,
            warmup_epochs=args.warmup_epochs,
            patience=args.patience,
            pretrained=not args.no_pretrained,
            input_size=load_config(args.config).model.input_size,
            augment=args.augment,
            clutter_dirs=load_config(args.config).clutter_dirs,
        )
    )
    return 0


def cmd_evaluate(args) -> int:
    from .training.evaluate import evaluate

    evaluate(
        Path(args.checkpoint),
        Path(args.manifest),
        Path(args.out),
        split=args.split,
        source=args.source,
    )
    return 0


def classify_paths(paths: list[Path], classifier, classes: tuple[str, ...]) -> list[dict]:
    """Label every image under `paths`. If a parent folder is a class name, the row also
    says whether the label is right (data/raw/phone/metal/blue_can/IMG_1.jpg -> metal)."""
    from .io_utils import imread

    exts = {".jpg", ".jpeg", ".png"}
    files: list[Path] = []
    for p in paths:
        files += [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.suffix.lower() in exts)
    rows = []
    for f in files:
        img = imread(f)
        if img is None:
            continue
        probs = classifier.predict(img)
        label = max(probs, key=lambda k: probs[k])
        truth = next(
            (part.lower() for part in reversed(f.parts[:-1]) if part.lower() in classes), None
        )
        rows.append({"file": f, "label": label, "probs": probs, "truth": truth})
    return rows


def cmd_classify(args) -> int:
    from .classifier import OnnxClassifier

    cfg = load_config(args.config)
    clf = OnnxClassifier(PROJECT_ROOT / cfg.model.path, cfg.model.providers)
    rows = classify_paths([Path(p) for p in args.paths], clf, clf.classes)
    if not rows:
        print("no images found")
        return 1
    thr = cfg.model.confidence_threshold
    for r in rows:
        conf = r["probs"][r["label"]]
        shown = r["label"] if conf >= thr else f"uncertain ({r['label']})"
        mark = "" if r["truth"] is None else ("  OK" if r["label"] == r["truth"] else "  WRONG")
        probs = " ".join(f"{k} {v:.2f}" for k, v in r["probs"].items())
        print(f"{shown:22s} {conf:.2f}  [{probs}]{mark}  {r['file']}")
    known = [r for r in rows if r["truth"] is not None]
    if known:
        right = sum(r["label"] == r["truth"] for r in known)
        print(f"\n{right}/{len(known)} correct ({100 * right / len(known):.1f} %)")
        for c in clf.classes:
            sub_rows = [r for r in known if r["truth"] == c]
            if sub_rows:
                ok = sum(r["label"] == c for r in sub_rows)
                print(f"  {c:8s} {ok}/{len(sub_rows)}")
    return 0


def cmd_export(args) -> int:
    from .training.export import export_onnx

    manifest = Path(args.manifest) if args.manifest else None
    providers = load_config(args.config).model.providers
    export_onnx(Path(args.checkpoint), Path(args.out), manifest=manifest, providers=providers)
    return 0


_STATE_COLORS = {"empty": (160, 160, 160), "moving": (0, 220, 255), "wait_clear": (0, 200, 0)}


def _run_with_window(pipe, max_items: int | None) -> int:
    """Same loop as VisionPipeline.run, plus a window showing what the trigger sees."""
    import time

    import cv2

    from .types import ClassificationResult

    if pipe.store:
        pipe.store.purge_old_images()
    done, flash_until = 0, 0.0
    while True:
        out = pipe.step()
        if out is False:
            break
        if isinstance(out, ClassificationResult):
            done, flash_until = done + 1, time.monotonic() + 1.0
        frame = pipe.last_frame
        if frame is not None:
            view = frame.copy()
            h, w = view.shape[:2]
            x, y, rw, rh = pipe.cfg.roi
            trig = pipe.trigger
            if pipe.face_blocked:
                color, state = (0, 0, 255), "FACE in ROI - dropped"
            elif pipe.too_dark:
                color, state = (0, 0, 255), "TOO DARK - check light"
            elif not trig.ready:
                color, state = (160, 160, 160), "learning empty background..."
            else:
                color = _STATE_COLORS[str(trig.state)]
                state = f"{trig.state}  change {trig.last_change * 100:4.1f}%"
            thick = 6 if time.monotonic() < flash_until else 2  # thick box = photo taken
            p0, p1 = (int(x * w), int(y * h)), (int((x + rw) * w), int((y + rh) * h))
            cv2.rectangle(view, p0, p1, color, thick)
            if pipe.last_box is not None and time.monotonic() < flash_until + 2.0:
                bx0, by0, bx1, by1 = pipe.last_box  # item crop the model looked at
                cv2.rectangle(
                    view,
                    (p0[0] + bx0, p0[1] + by0),
                    (p0[0] + bx1, p0[1] + by1),
                    (255, 255, 0),
                    2,
                )
            cv2.putText(view, state, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            r = pipe.last_result
            if r is not None:
                probs = "  ".join(f"{k} {v:.2f}" for k, v in r.probs.items())
                cv2.putText(
                    view,
                    f"#{r.item_id} {r.label.upper()} {r.confidence:.2f}   ({probs})",
                    (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )
            cv2.putText(
                view, "q = quit", (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
            )
            cv2.imshow("smartbin run", view)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break
        if max_items is not None and done >= max_items:
            break
    cv2.destroyAllWindows()
    return done


def cmd_run(args) -> int:
    from .camera import FolderCamera
    from .output import StdoutSink, TcpJsonSink
    from .pipeline import build_pipeline

    cfg = _cfg(args)
    sink = TcpJsonSink(args.host, args.port) if args.tcp else StdoutSink()
    source = FolderCamera(args.folder) if args.folder else None
    pipe = build_pipeline(sink=sink, source=source, cfg=cfg)
    try:
        n = _run_with_window(pipe, args.max_items) if args.show else pipe.run(args.max_items)
    except KeyboardInterrupt:
        n = -1
    finally:
        pipe.source.release()
    logging.info("stopped (%s items)", n if n >= 0 else "interrupted")
    return 0


# ---------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="smartbin", description="Smart Recycling Bin - vision")
    p.add_argument("--config", type=Path, help="extra YAML to merge on top of configs/")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor").set_defaults(func=cmd_doctor)
    sub.add_parser("cameras").set_defaults(func=cmd_cameras)

    s = sub.add_parser("preview")
    s.add_argument("--camera", type=int)
    s.set_defaults(func=cmd_preview)

    s = sub.add_parser("capture")
    s.add_argument("--camera", type=int)
    s.add_argument("--out", default=str(PROJECT_ROOT / "data" / "raw" / "own"))
    s.set_defaults(func=cmd_capture)

    s = sub.add_parser("prepare")
    s.add_argument("sources", nargs="+", help="folders with <class>/<image> inside")
    s.add_argument("--out", default=str(PROJECT_ROOT / "data" / "processed" / "splits.csv"))
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("train")
    s.add_argument("--manifest", default=str(PROJECT_ROOT / "data" / "processed" / "splits.csv"))
    s.add_argument("--out", default=str(PROJECT_ROOT / "models"))
    s.add_argument("--epochs", type=int, default=15)
    s.add_argument("--batch-size", type=int, default=32)
    s.add_argument("--lr", type=float, default=1e-3)
    s.add_argument("--warmup-epochs", type=int, default=3, help="epochs with frozen backbone")
    s.add_argument("--patience", type=int, default=7, help="early-stop after N bad epochs")
    s.add_argument(
        "--arch",
        choices=["mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0"],
        default="mobilenet_v3_large",
    )
    s.add_argument(
        "--augment",
        choices=["basic", "strong", "background", "hands"],
        default="hands",
        help="training augmentation (strong = camera-like changes, background = strong + "
        "items shrunk onto plain surfaces, hands = background + busy surfaces + synthetic "
        "fingers over the item)",
    )
    s.add_argument("--no-pretrained", action="store_true", help="offline / smoke test only")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("evaluate")
    s.add_argument("--checkpoint", default=str(PROJECT_ROOT / "models" / "classifier.pt"))
    s.add_argument("--manifest", default=str(PROJECT_ROOT / "data" / "processed" / "splits.csv"))
    s.add_argument("--out", default=str(PROJECT_ROOT / "models" / "eval"))
    s.add_argument("--split", default="test", choices=["val", "test"])
    s.add_argument("--source", help="only images from this source folder, e.g. own")
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("classify", help="label still photos without camera or trigger")
    s.add_argument("paths", nargs="+", help="image files or folders (searched recursively)")
    s.set_defaults(func=cmd_classify)

    s = sub.add_parser("export")
    s.add_argument("--checkpoint", default=str(PROJECT_ROOT / "models" / "classifier.pt"))
    s.add_argument("--out", default=str(PROJECT_ROOT / "models" / "classifier.onnx"))
    s.add_argument(
        "--manifest",
        default=str(PROJECT_ROOT / "data" / "processed" / "splits.csv"),
        help="test images for the real-image parity check ('' to skip)",
    )
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("run")
    s.add_argument("--camera", type=int)
    s.add_argument("--folder", help="use a folder of images instead of the webcam")
    s.add_argument("--tcp", action="store_true", help="send results to the backend over TCP")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=5055)
    s.add_argument("--max-items", type=int)
    s.add_argument("--show", action="store_true", help="window with ROI, trigger state, label")
    s.set_defaults(func=cmd_run)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
