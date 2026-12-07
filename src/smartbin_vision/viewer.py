"""OpenCV windows: `preview`, the live window of `run --show` / `livetest`, and the key
prompts of `livetest` (true class, item name). Everything that draws on screen lives here;
the pipeline itself never opens a window, so it also runs headless (backend, tests).
"""

from __future__ import annotations

from typing import Any

from .config import PROJECT_ROOT, Config


def paste_inset(view, img, size: int = 180) -> None:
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


def draw_grid(view) -> None:
    """Thin grid every 0.1 of the frame with its value, to read ROI numbers for `smartbin roi`."""
    import cv2

    h, w = view.shape[:2]
    for i in range(1, 10):
        x, y = int(w * i / 10), int(h * i / 10)
        cv2.line(view, (x, 0), (x, h), (110, 110, 110), 1)
        cv2.line(view, (0, y), (w, y), (110, 110, 110), 1)
        cv2.putText(view, f"{i / 10:.1f}", (x + 3, h - 30), 0, 0.45, (200, 200, 200), 1)
        cv2.putText(view, f"{i / 10:.1f}", (w - 40, y - 4), 0, 0.45, (200, 200, 200), 1)


def run_preview(cfg: Config) -> int:
    """`smartbin preview`: live view, ROI drawing / keys / save, face and item boxes, live label."""
    import cv2

    from .camera import OpenCVCamera
    from .classifier import live_label, try_load_onnx
    from .config import save_local_roi
    from .privacy import ROI_KEYS, FaceGuard, crop_roi, key_name, nudge_roi, roi_from_points
    from .trigger import ItemTrigger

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
                    paste_inset(view, seen)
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
            draw_grid(view)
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


def short_live_label(
    probs: dict[str, float], threshold: float, class_thresholds: dict[str, float]
) -> tuple[str, bool]:
    """Short on-screen label for the item box: "METAL 0.91", or "? metal 0.55" when the top
    class is below its threshold (the pipeline would say uncertain). Returns (text, sure)."""
    top = max(probs, key=lambda k: probs[k])
    sure = probs[top] >= class_thresholds.get(top, threshold)
    return (f"{top.upper()} {probs[top]:.2f}" if sure else f"? {top} {probs[top]:.2f}"), sure


STATE_COLORS = {"empty": (160, 160, 160), "moving": (0, 220, 255), "wait_clear": (0, 200, 0)}


def run_with_window(pipe, max_items: int | None, ask=None) -> int:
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
                color = STATE_COLORS[str(trig.state)]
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


def ask_truth(view, result, keys: dict[int, str]) -> str | None:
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


ENTER_KEYS = (10, 13)
BACKSPACE_KEYS = (8, 127)
ESC_KEY = 27


def name_from_keys(keys: list[int], known: list[str], auto: str) -> tuple[str | None, str]:
    """Item name typed in the window -> (name, text typed so far). 1-9 as the FIRST key picks
    an earlier item of this class (a repeat); otherwise the typed text (letters, digits,
    space, - _) is the name; Enter alone gives `auto`; Esc = no name (""). The name is None
    while the keys have not ended with Enter / Esc / a pick yet."""
    text = ""
    for key in keys:
        if key in ENTER_KEYS:
            return text.strip() or auto, text
        if key == ESC_KEY:
            return "", text
        if key in BACKSPACE_KEYS:
            text = text[:-1]
        elif not text and ord("1") <= key <= ord("9") and key - ord("1") < len(known):
            return known[key - ord("1")], text
        elif 32 <= key < 127 and (chr(key).isalnum() or chr(key) in " -_"):
            text += chr(key)
    return None, text


def ask_item_name(view, result, truth: str, known: list[str], auto: str) -> str:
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
