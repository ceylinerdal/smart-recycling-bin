"""One command, many sub-commands. Same on Windows and macOS:

    smartbin doctor            check Python, libraries, device, cameras
    smartbin cameras           list working camera indices
    smartbin preview           live view with ROI box, grid and privacy status
    smartbin roi [X Y W H]     show or set the ROI from the terminal (no window needed)
    smartbin capture           collect labelled dataset photos
    smartbin prepare           build train/val/test split manifest
    smartbin train             train the classifier
    smartbin evaluate          accuracy, per-class report, confusion matrix
    smartbin export            export to ONNX (+ check against torch)
    smartbin classify PATH     label still photos (files or folders), no camera / trigger
    smartbin promote FOLDER    make a trained + exported model live, keep the old one
    smartbin purge             delete all runtime images now (KVKK, after a test)
    smartbin livetest          live test in the bin with true labels -> report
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
    if not model.exists():
        print(f"model: not trained yet ({model})")
    else:
        from .classifier import model_files_problem

        problem = model_files_problem(model)
        print(f"model: {'MISMATCH - ' + problem if problem else 'found'} ({model})")
        ok = ok and problem is None
    return 0 if ok else 1


def cmd_cameras(args) -> int:
    from .camera import describe_cameras

    found = describe_cameras()
    if not found:
        print("no working camera found")
        return 1
    configured = load_config(args.config).camera.index
    print("working cameras (default size):")
    for i, w, h in found:
        mark = "   <- camera.index in your config" if i == configured else ""
        print(f"  {i}: {w}x{h}{mark}")
    print("Plug the USB webcam in / out and run this again to see which index it is;")
    print("put that index in configs/local.yaml (camera: index: N).")
    return 0


def _auto_roi(args) -> int:
    """smartbin roi --auto: find the plain floor of the EMPTY bin and save it as the ROI.
    Frames are only looked at, never stored; a frame with a face stops the command."""
    from .camera import OpenCVCamera
    from .config import save_local_roi
    from .floor_roi import find_floor_roi, median_view
    from .io_utils import imread
    from .privacy import FaceGuard

    cfg = _cfg(args)
    if args.image:
        img = imread(Path(args.image))
        if img is None:
            print(f"cannot read {args.image}")
            return 2
        frames = [img]
    else:
        guard = FaceGuard(
            detector=cfg.privacy.face_detector,
            score_threshold=cfg.privacy.face_score_threshold,
            scope="frame",
        )
        frames = []
        with OpenCVCamera(cfg.camera) as cam:
            while len(frames) < cfg.roi_auto.frames:
                frame = cam.read()
                if frame is None:
                    print("no frame from the camera")
                    return 1
                if guard.contains_face(frame):
                    print("a face is in view - empty the view and try again (nothing saved)")
                    return 1
                frames.append(frame)
    roi, reason = find_floor_roi(median_view(frames), cfg.roi_auto)
    print(reason)
    if roi is None:
        print("set it by hand: smartbin roi X Y WIDTH HEIGHT  (grid in `smartbin preview`)")
        return 1
    if args.dry_run:
        print(f"roi would be {list(roi)} (not saved, --dry-run)")
        return 0
    path = save_local_roi(roi)
    print(f"saved roi {list(roi)} to {path}")
    print("check it: smartbin preview  (the ROI box must lie on the floor only)")
    return 0


def cmd_roi(args) -> int:
    """Show or set the ROI without a window: smartbin roi X Y WIDTH HEIGHT (fractions),
    or find it by itself in the empty bin: smartbin roi --auto."""
    from .config import save_local_roi
    from .privacy import check_roi

    if args.auto:
        if args.values:
            print("give either --auto or X Y WIDTH HEIGHT, not both")
            return 2
        return _auto_roi(args)
    if not args.values:
        cfg = _cfg(args)
        print(f"roi: {list(cfg.roi)}  (x, y, width, height as fractions of the frame)")
        print("set it:  smartbin roi X Y WIDTH HEIGHT   e.g. smartbin roi 0.30 0.55 0.40 0.35")
        print("or let it find the floor of the EMPTY bin:  smartbin roi --auto")
        print("the grid in `smartbin preview` shows these fractions")
        return 0
    try:
        roi = check_roi(tuple(args.values))
    except ValueError as e:
        print(e)
        return 2
    path = save_local_roi(roi)
    print(f"saved roi {list(roi)} to {path}")
    return 0


def cmd_preview(args) -> int:
    from .viewer import run_preview

    return run_preview(_cfg(args))


def cmd_capture(args) -> int:
    from .capture import run_capture
    from .classifier import try_load_onnx

    cfg = _cfg(args)
    clf = try_load_onnx(PROJECT_ROOT / cfg.model.path, cfg.model.providers, cfg.model.tta)
    if clf is None:
        print("no model found - capture works, but without the live label")
    counts = run_capture(cfg, Path(args.out), clf)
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


def cmd_classify(args) -> int:
    from .batch import classify_paths, item_mistakes
    from .classifier import OnnxClassifier

    cfg = load_config(args.config)
    clf = OnnxClassifier(PROJECT_ROOT / cfg.model.path, cfg.model.providers, cfg.model.tta)
    rows = classify_paths([Path(p) for p in args.paths], clf, clf.classes)
    if not rows:
        print("no images found")
        return 1
    for r in rows:
        conf = r["probs"][r["label"]]
        # same rule as the live pipeline: per-class threshold, else the global one
        thr = cfg.model.class_thresholds.get(r["label"], cfg.model.confidence_threshold)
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
        items = {(r["truth"], r["item"]) for r in known if r["item"] is not None}
        bad = item_mistakes(known)
        if items:
            print(f"\nitems: {len(items) - len(bad)}/{len(items)} always right")
        for m in bad:
            print(
                f"  {m['truth']:8s} {m['item']:16s} {m['wrong']}/{m['photos']} wrong"
                f"  (mostly -> {m['as']})"
            )
    return 0


def cmd_purge(args) -> int:
    from .storage import RuntimeStore

    cfg = load_config(args.config)
    store = RuntimeStore(cfg.runtime_dir)
    n = store.purge_all_images(results=args.results)
    extra = (
        " and results.jsonl" if args.results else " (results.jsonl kept: labels only, no images)"
    )
    print(f"deleted {n} runtime image file(s) in {store.images_dir}{extra}")
    return 0


def cmd_promote(args) -> int:
    from .promote import model_version, promote

    models_dir = PROJECT_ROOT / "models"
    old = model_version(models_dir)
    try:
        backup = promote(Path(args.folder), models_dir, args.backup)
    except (FileNotFoundError, FileExistsError, ValueError) as e:
        print(f"not promoted: {e}")
        return 1
    if backup is not None:
        print(f"previous live model ({old}) moved to {backup}")
    print(f"live model is now {model_version(models_dir)} (from {args.folder})")
    return 0


def cmd_export(args) -> int:
    from .training.export import export_onnx

    manifest = Path(args.manifest) if args.manifest else None
    providers = load_config(args.config).model.providers
    export_onnx(Path(args.checkpoint), Path(args.out), manifest=manifest, providers=providers)
    return 0


def cmd_livetest(args) -> int:
    import time

    from .capture import DEFAULT_KEYS
    from .livetest import (
        append_row,
        auto_name,
        format_report,
        known_items,
        livetest_files,
        make_row,
        read_many,
        read_rows,
        report,
    )
    from .output import StdoutSink
    from .pipeline import build_pipeline
    from .viewer import ask_item_name, ask_truth, run_with_window

    cfg = _cfg(args)
    folder = cfg.runtime_dir / "livetest"
    if args.report is not None:
        paths = [Path(p) for p in args.report] or livetest_files(folder)
        if not paths:
            print(f"no live-test files in {folder}")
            return 1
        print("files: " + ", ".join(p.name for p in paths))
        print(format_report(report(read_many(paths))))
        return 0

    if args.out:
        out = Path(args.out)
    elif args.resume and livetest_files(folder):
        out = livetest_files(folder)[-1]
    else:
        out = folder / time.strftime("livetest_%Y%m%d_%H%M%S.csv")
    rows = read_rows(out) if out.exists() else []
    answered = len(rows)
    if answered >= args.items:
        print(f"{out.name} already has {answered} items (--items {args.items})")
        print(format_report(report(read_rows(out))))
        return 0
    keys = {ord(DEFAULT_KEYS.get(c, c[0])): c for c in cfg.classes}

    def ask(view, result) -> bool:
        nonlocal answered
        truth = ask_truth(view, result, keys)
        if truth is None:
            return False
        if truth:
            item = ""
            if not args.no_names:
                item = ask_item_name(
                    view, result, truth, known_items(rows, truth), auto_name(rows, truth)
                )
            row = make_row(result, truth, item)
            append_row(out, row)
            rows.append(row)
            answered += 1
            print(f"answered {answered}/{args.items}  ({truth}: {item or 'no name'})")
        return answered < args.items

    pipe = build_pipeline(sink=StdoutSink(), cfg=cfg)
    if answered:
        print(f"continuing {out.name}: {answered} items done, {args.items - answered} to go")
    print(f"live test: {args.items} items. Drop one item, hands away, answer its true class.")
    try:
        run_with_window(pipe, None, ask=ask)
    except KeyboardInterrupt:
        pass
    finally:
        pipe.source.release()
    if not out.exists():
        print("no items answered")
        return 1
    print(format_report(report(read_rows(out))))
    print(f"\nrows: {out}")
    if answered < args.items:
        print(f"stopped at {answered}/{args.items} - continue with: smartbin livetest --resume")
    print("runtime images of this test: smartbin purge")
    return 0


def cmd_run(args) -> int:
    from .camera import FolderCamera
    from .output import StdoutSink, TcpJsonSink
    from .pipeline import build_pipeline
    from .viewer import run_with_window

    cfg = _cfg(args)
    sink = TcpJsonSink(args.host, args.port) if args.tcp else StdoutSink()
    source = FolderCamera(args.folder) if args.folder else None
    pipe = build_pipeline(sink=sink, source=source, cfg=cfg)
    try:
        n = run_with_window(pipe, args.max_items) if args.show else pipe.run(args.max_items)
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

    s = sub.add_parser(
        "roi", help="show the ROI, set it (smartbin roi X Y WIDTH HEIGHT) or find it (--auto)"
    )
    s.add_argument("values", nargs="*", type=float, metavar="N")
    s.add_argument("--auto", action="store_true", help="find the floor of the EMPTY bin")
    s.add_argument("--camera", type=int)
    s.add_argument("--image", help="--auto on a photo of the empty bin instead of the camera")
    s.add_argument("--dry-run", action="store_true", help="--auto: print, do not save")
    s.set_defaults(func=cmd_roi)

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

    s = sub.add_parser(
        "livetest", help="live test: drop items, answer the true class, get a report"
    )
    s.add_argument("--camera", type=int)
    s.add_argument("--items", type=int, default=20, help="items in total (also when resuming)")
    s.add_argument("--out", help="CSV file (default runtime/livetest/livetest_<time>.csv)")
    s.add_argument(
        "--no-names", action="store_true", help="do not ask for the item name after each result"
    )
    s.add_argument("--resume", action="store_true", help="continue the newest test file")
    s.add_argument(
        "--report",
        nargs="*",
        metavar="CSV",
        help="no camera: one report of these files (none given = every test file)",
    )
    s.set_defaults(func=cmd_livetest)

    s = sub.add_parser("purge", help="delete all runtime images now (dataset not touched)")
    s.add_argument("--results", action="store_true", help="also delete runtime/results.jsonl")
    s.set_defaults(func=cmd_purge)

    s = sub.add_parser("promote", help="make a trained model live, keep the old one")
    s.add_argument(
        "folder", help="folder with classifier.onnx + classifier.json, e.g. models/exp_own25"
    )
    s.add_argument("--backup", help="folder name for the old live model (default: its version)")
    s.set_defaults(func=cmd_promote)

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
