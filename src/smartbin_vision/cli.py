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
from typing import Any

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


def _paste_inset(view, img, size: int = 180) -> None:
    """Draw `img` (what the model is given) as a small picture in the top-right corner."""
    import cv2

    h, w = view.shape[:2]
    if img.size == 0 or w < size + 20 or h < size + 40:
        return
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    x0, y0 = w - size - 10, 30
    view[y0 : y0 + size, x0 : x0 + size] = small
    cv2.rectangle(view, (x0 - 1, y0 - 1), (x0 + size, y0 + size), (0, 220, 255), 2)
    cv2.putText(view, "model sees", (x0, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)


def _draw_grid(view) -> None:
    """Thin grid every 0.1 of the frame with its value, to read ROI numbers for `smartbin roi`."""
    import cv2

    h, w = view.shape[:2]
    for i in range(1, 10):
        x, y = int(w * i / 10), int(h * i / 10)
        cv2.line(view, (x, 0), (x, h), (110, 110, 110), 1)
        cv2.line(view, (0, y), (w, y), (110, 110, 110), 1)
        cv2.putText(view, f"{i / 10:.1f}", (x + 3, h - 30), 0, 0.45, (200, 200, 200), 1)
        cv2.putText(view, f"{i / 10:.1f}", (w - 40, y - 4), 0, 0.45, (200, 200, 200), 1)


def cmd_roi(args) -> int:
    """Show or set the ROI without a window: smartbin roi X Y WIDTH HEIGHT (fractions)."""
    from .config import save_local_roi
    from .privacy import check_roi

    if not args.values:
        cfg = _cfg(args)
        print(f"roi: {list(cfg.roi)}  (x, y, width, height as fractions of the frame)")
        print("set it:  smartbin roi X Y WIDTH HEIGHT   e.g. smartbin roi 0.30 0.55 0.40 0.35")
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
    import cv2

    from .camera import OpenCVCamera
    from .classifier import live_label, try_load_onnx
    from .config import save_local_roi
    from .privacy import ROI_KEYS, FaceGuard, crop_roi, key_name, nudge_roi, roi_from_points
    from .trigger import ItemTrigger

    cfg = _cfg(args)
    guard = FaceGuard.from_config(cfg)
    # The empty floor is learned by itself (b forces it); then the label is for the item only
    # (yellow box), the same crop live sorting and capture use. A new ROI forgets the floor.
    trigger = ItemTrigger(cfg.trigger)
    clf = try_load_onnx(PROJECT_ROOT / cfg.model.path, cfg.model.providers, cfg.model.tta)
    if clf is None:
        print("no model found - preview works, but without the live label")
    window = "smartbin preview"
    # Drag with the mouse to draw a new ROI; s = save it to configs/local.yaml, r = reset.
    drag: dict[str, Any] = {"start": None, "now": None, "size": (1, 1)}
    roi = saved_roi = cfg.roi

    def on_mouse(event, mx, my, _flags, _param):
        nonlocal roi, trigger
        if event == cv2.EVENT_LBUTTONDOWN:
            drag["start"] = drag["now"] = (mx, my)
        elif event == cv2.EVENT_MOUSEMOVE and drag["start"] is not None:
            drag["now"] = (mx, my)
        elif event == cv2.EVENT_LBUTTONUP and drag["start"] is not None:
            new = roi_from_points(drag["start"], (mx, my), *drag["size"])
            drag["start"] = drag["now"] = None
            if new is not None:
                roi = new
                guard.roi = new  # the face check follows the new ROI at once
                trigger = ItemTrigger(cfg.trigger)

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)
    with OpenCVCamera(cfg.camera) as cam:
        while True:
            frame = cam.read()
            if frame is None:
                break
            view = frame.copy()
            h, w = view.shape[:2]
            drag["size"] = (w, h)
            x, y, rw, rh = roi
            face = guard.contains_face(frame)
            color = (0, 0, 255) if face else (0, 255, 0)
            cv2.rectangle(
                view, (int(x * w), int(y * h)), (int((x + rw) * w), int((y + rh) * h)), color, 2
            )
            if drag["start"] is not None:
                cv2.rectangle(view, drag["start"], drag["now"], (0, 220, 255), 2)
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
                status = "face outside ROI - ok"
            else:
                status = "ROI ok"
            cv2.putText(view, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            roi_text = "roi: [" + ", ".join(f"{v:.3f}" for v in roi) + "]"
            roi_text += "" if roi == saved_roi else "  NOT SAVED (s = save)"
            cv2.putText(view, roi_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
            chamber = None if face else crop_roi(frame, roi)
            if chamber is not None:
                # Learns the empty floor by itself once the view is still (b forces it now),
                # follows slow light changes, and finds the item like the live pipeline.
                trigger.update(chamber)
            if clf is not None and chamber is not None:
                rx, ry = int(x * w), int(y * h)
                box = trigger.item_box(chamber, cfg.model.item_margin) if trigger.ready else None
                if trigger.ready and box is None:
                    line, sure = "model: floor empty - put an item in", True
                elif box is not None:  # locked on the item: label only what is in the yellow box
                    bx0, by0, bx1, by1 = box
                    cv2.rectangle(
                        view, (rx + bx0, ry + by0), (rx + bx1, ry + by1), (0, 220, 255), 2
                    )
                    cv2.putText(
                        view,
                        "ITEM",
                        (rx + bx0, max(ry + by0 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 220, 255),
                        2,
                    )
                    seen = chamber[by0:by1, bx0:bx1]
                    _paste_inset(view, seen)
                    text, sure = live_label(
                        clf.predict(seen),
                        cfg.model.confidence_threshold,
                        cfg.model.class_thresholds,
                    )
                    line = "item: " + text
                else:  # floor not learned yet: label the whole ROI
                    text, sure = live_label(
                        clf.predict(chamber),
                        cfg.model.confidence_threshold,
                        cfg.model.class_thresholds,
                    )
                    line = "learning empty floor (keep it empty) - whole ROI: " + text
                cv2.putText(
                    view,
                    line,
                    (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0) if sure else (0, 220, 255),
                    2,
                )
            cv2.putText(
                view,
                "drag, arrows or i/j/k/l move, +/- size = new ROI  s = save  r = reset  "
                "b = re-learn empty floor  q = quit",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )
            _draw_grid(view)
            cv2.imshow(window, view)
            key = key_name(cv2.waitKeyEx(1))
            if key == "q":
                break
            if key == "s" and roi != saved_roi:
                path = save_local_roi(roi)
                saved_roi = roi
                print(f"saved roi {list(roi)} to {path}")
            if key == "r":
                roi = saved_roi
                guard.roi = roi
                trigger = ItemTrigger(cfg.trigger)
            if key in ROI_KEYS:
                roi = nudge_roi(roi, key)
                guard.roi = roi
                trigger = ItemTrigger(cfg.trigger)
                print(f"roi {list(roi)}  (s = save)")
            if key == "b" and chamber is not None:
                trigger.set_background(chamber)
                print("empty floor learned - the label now follows the item")
    cv2.destroyAllWindows()
    if roi != saved_roi:
        print(
            f"ROI not saved. To keep it, put this line in configs/local.yaml:\n  roi: {list(roi)}"
        )
    return 0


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
        rows.append(
            {
                "file": f,
                "label": label,
                "probs": probs,
                "truth": truth,
                "item": _item_name(f, classes),
            }
        )
    return rows


def _item_name(f: Path, classes: tuple[str, ...]) -> str | None:
    """Which physical item a photo shows: the number in a capture file name
    (paper_i007_... -> i007), else the folder between the class folder and the file
    (phone/metal/blue_can/IMG_1.jpg -> blue_can), else None."""
    from .capture import item_of

    number = item_of(f.name)
    if number is not None:
        return f"i{number:03d}"
    parent = f.parent.name
    if parent.lower() not in classes and f.parent.parent.name.lower() in classes:
        return parent
    return None


def item_mistakes(rows: list[dict]) -> list[dict]:
    """Items with at least one wrong photo, worst first: true class, item, photos,
    wrong photos and the label they were given most often."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        if r["truth"] is not None and r.get("item") is not None:
            groups.setdefault((r["truth"], r["item"]), []).append(r)
    out = []
    for (truth, item), rs in groups.items():
        wrong = [r["label"] for r in rs if r["label"] != truth]
        if wrong:
            given = max(set(wrong), key=wrong.count)
            out.append(
                {"truth": truth, "item": item, "photos": len(rs), "wrong": len(wrong), "as": given}
            )
    return sorted(out, key=lambda m: (-m["wrong"] / m["photos"], m["truth"], m["item"]))


def cmd_classify(args) -> int:
    from .classifier import OnnxClassifier

    cfg = load_config(args.config)
    clf = OnnxClassifier(PROJECT_ROOT / cfg.model.path, cfg.model.providers, cfg.model.tta)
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


def short_live_label(
    probs: dict[str, float], threshold: float, class_thresholds: dict[str, float]
) -> tuple[str, bool]:
    """Short on-screen label for the item box: "METAL 0.91", or "? metal 0.55" when the top
    class is below its threshold (the pipeline would say uncertain). Returns (text, sure)."""
    top = max(probs, key=lambda k: probs[k])
    sure = probs[top] >= class_thresholds.get(top, threshold)
    return (f"{top.upper()} {probs[top]:.2f}" if sure else f"? {top} {probs[top]:.2f}"), sure


_STATE_COLORS = {"empty": (160, 160, 160), "moving": (0, 220, 255), "wait_clear": (0, 200, 0)}


def _run_with_window(pipe, max_items: int | None, ask=None) -> int:
    """Same loop as VisionPipeline.run, plus a window showing what the trigger sees.
    `ask(view, result) -> bool` is called after each result (livetest); False stops."""
    import time

    import cv2

    from .privacy import crop_roi
    from .types import ClassificationResult

    if pipe.store:
        pipe.store.purge_old_images()
    done, flash_until = 0, 0.0
    every = pipe.cfg.model.live_label_every
    frame_no, seen_text, seen_sure = 0, "", False  # live on-screen label of the item in view
    while True:
        frame_no += 1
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
                if trig.arm_in_view:
                    state += "  (hand in view - waiting)"
            thick = 6 if time.monotonic() < flash_until else 2  # thick box = photo taken
            p0, p1 = (int(x * w), int(y * h)), (int((x + rw) * w), int((y + rh) * h))
            cv2.rectangle(view, p0, p1, color, thick)
            if trig.ready and not pipe.face_blocked and not pipe.too_dark:
                # Item found automatically (what differs from the empty floor), every frame.
                chamber = crop_roi(frame, pipe.cfg.roi)
                live = trig.item_box(chamber, pipe.cfg.model.item_margin)
                if live is None:
                    seen_text = ""
                else:
                    ix0, iy0, ix1, iy1 = live
                    if every > 0 and (not seen_text or frame_no % every == 0):
                        # Label the item the moment it is seen (screen only, not sent).
                        seen_text, seen_sure = short_live_label(
                            pipe.classifier.predict(chamber[iy0:iy1, ix0:ix1]),
                            pipe.cfg.model.confidence_threshold,
                            pipe.cfg.model.class_thresholds,
                        )
                    box_color = (0, 200, 0) if seen_text and seen_sure else (0, 220, 255)
                    cv2.rectangle(
                        view,
                        (p0[0] + ix0, p0[1] + iy0),
                        (p0[0] + ix1, p0[1] + iy1),
                        box_color,
                        2,
                    )
                    cv2.putText(
                        view,
                        f"ITEM {seen_text}".rstrip(),
                        (p0[0] + ix0, max(p0[1] + iy0 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        box_color,
                        2,
                    )
            else:
                seen_text = ""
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
            if ask is not None and isinstance(out, ClassificationResult) and not ask(view, out):
                break
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break
        if max_items is not None and done >= max_items:
            break
    cv2.destroyAllWindows()
    return done


def _ask_truth(view, result, keys: dict[int, str]) -> str | None:
    """Show the result and wait for the true class key. Returns the class, "" to skip the
    item, or None to stop the test."""
    import cv2

    names = "  ".join(f"{chr(k)}={c}" for k, c in keys.items())
    prompt = view.copy()
    h = prompt.shape[0]
    cv2.rectangle(prompt, (0, h - 70), (prompt.shape[1], h), (0, 0, 0), -1)
    cv2.putText(
        prompt,
        f"TRUE class of item #{result.item_id}?  {names}  x=skip  q=stop",
        (10, h - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 220, 255),
        2,
    )
    cv2.imshow("smartbin run", prompt)
    while True:
        key = cv2.waitKey(0) & 0xFF
        if key in keys:
            return keys[key]
        if key == ord("x"):
            return ""
        if key == ord("q"):
            return None


_ENTER_KEYS = (10, 13)
_BACKSPACE_KEYS = (8, 127)
_ESC_KEY = 27


def name_from_keys(keys: list[int], known: list[str], auto: str) -> tuple[str | None, str]:
    """Item name typed in the window -> (name, text typed so far). 1-9 as the FIRST key picks
    an earlier item of this class (a repeat); otherwise the typed text (letters, digits,
    space, - _) is the name; Enter alone gives `auto`; Esc = no name (""). The name is None
    while the keys have not ended with Enter / Esc / a pick yet."""
    text = ""
    for key in keys:
        if key in _ENTER_KEYS:
            return text.strip() or auto, text
        if key == _ESC_KEY:
            return "", text
        if key in _BACKSPACE_KEYS:
            text = text[:-1]
        elif not text and ord("1") <= key <= ord("9") and key - ord("1") < len(known):
            return known[key - ord("1")], text
        elif 32 <= key < 127 and (chr(key).isalnum() or chr(key) in " -_"):
            text += chr(key)
    return None, text


def _ask_item_name(view, result, truth: str, known: list[str], auto: str) -> str:
    """Ask which physical item this was, in the window (see `name_from_keys`)."""
    import cv2

    keys: list[int] = []
    while True:
        name, shown = name_from_keys(keys, known, auto)
        if name is not None:
            return name
        prompt = view.copy()
        h, w = prompt.shape[:2]
        lines = [f"#{result.item_id} is {truth.upper()}. Item name: {shown}_"]
        lines.append(f"new name + Enter | Enter = {auto} | Esc = none")
        if known:
            earlier = "  ".join(f"{i}={n}" for i, n in enumerate(known[:9], 1))
            lines.append(f"SAME item as before? press {earlier}")
        top = h - 30 * len(lines) - 20
        cv2.rectangle(prompt, (0, top), (w, h), (0, 0, 0), -1)
        for i, line in enumerate(lines):
            cv2.putText(
                prompt,
                line,
                (10, top + 28 + 30 * i),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 220, 255),
                2,
            )
        cv2.imshow("smartbin run", prompt)
        keys.append(cv2.waitKey(0) & 0xFF)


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
        truth = _ask_truth(view, result, keys)
        if truth is None:
            return False
        if truth:
            item = ""
            if not args.no_names:
                item = _ask_item_name(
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
        _run_with_window(pipe, None, ask=ask)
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

    s = sub.add_parser("roi", help="show the ROI, or set it: smartbin roi X Y WIDTH HEIGHT")
    s.add_argument("values", nargs="*", type=float, metavar="N")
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
