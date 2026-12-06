# Compute platform — laptop (decided 5 Dec 2026: no Raspberry Pi)

Status 5 Dec 2026. Measured on the MacBook (M4) with the live model
`mobilenet_v3_large-20261202-2140` (ONNX Runtime, CPU). The Raspberry Pi numbers are
**estimates** from the measured single-thread times — no Pi was available. Re-measure on a
real Pi with `smartbin doctor` + a short `smartbin run` before relying on them.

## 1. What costs time

The pipeline does two kinds of work:

| Work | When | MacBook M4, 1 thread | MacBook M4, 4 threads |
|---|---|---:|---:|
| FaceGuard (YuNet) | **every frame** | 11.9 ms | 4.6 ms |
| Trigger (160×120 grey diff) | every frame | < 1 ms | < 1 ms |
| Classify one crop | once per item (≤ 3 with retakes) | 7.9 ms | 5.3 ms |
| Classify with TTA (4 views) | once per item | 43.0 ms | 20.3 ms |

The per-frame cost (FaceGuard) decides the frame rate, and the frame rate decides how long the
trigger waits (`stable_frames: 6` still frames before the photo).

## 2. Estimate for a Raspberry Pi

Rough factor for small CNNs on CPU vs one M4 core: Pi 4 (Cortex-A72) ≈ 8–12× slower,
Pi 5 (Cortex-A76) ≈ 3–5× slower; 4 threads on the Pi help ≈ 2–3×.

| | FaceGuard / frame | Frames / s | Trigger wait (6 frames) | Classify + TTA | Per item (target < 1 s) |
|---|---:|---:|---:|---:|---|
| MacBook M4 (measured) | 5 ms | 30 (camera limit) | 0.2 s | 20 ms | ~0.2–0.3 s ✅ |
| Pi 5, 4 threads (est.) | 15–25 ms | 25–30 | 0.2–0.25 s | 60–100 ms | ~0.3–0.4 s ✅ |
| Pi 4, 4 threads (est.) | 40–60 ms | 15–20 | 0.3–0.4 s | 150–250 ms | ~0.5–0.7 s ⚠️ tight |

If a Pi 4 is too slow, settings that help without code changes: `model.tta: false`
(classification ÷ 4, a little less accurate), camera `width/height` 640×480 (FaceGuard
faster), `trigger.stable_frames` 6 → 4.

## 3. Decision (5 Dec 2026): laptop, no Raspberry Pi

- **The laptop runs vision for the demos and the jury.** It is measured, has margin
  (~0.3 s per item vs 1 s), and the architecture already says "laptop classifies". The
  Arduino Uno talks to the laptop over USB serial.
- **No Raspberry Pi.** It would add a purchase, set-up time and risk with no gain for the
  grade, and a Pi 4 would be borderline on the 1 s target. §2 is kept only as the reason for
  the report; the code still runs on Linux if this is ever revisited.
- Whatever runs vision must also run the backend (Tolgahan) or reach it over TCP
  (`smartbin run --tcp --port 5055`).

## 4. How to re-measure

```
smartbin doctor
smartbin run --show
```
`latency_ms` in every result is the time from the photo to the JSON message; the live test
(`smartbin livetest --report`) prints the median and the maximum.
