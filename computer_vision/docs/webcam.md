# USB webcam — what to buy and how to set it up

Decision (2026-12-02): the bin uses **one USB webcam on top, looking straight down** into the
input chamber (not the laptop's built-in camera). This note is for buying it (team / bill of
materials) and for mounting it (Abla). Vision code does not depend on a brand.

## 1. Requirements

| Need | Why | Check before buying |
|---|---|---|
| **UVC** ("plug and play", no driver) | Works the same on Windows, macOS, Linux and a Raspberry Pi | Product page says UVC / driver-free |
| **1280 × 720 or more**, 30 fps | The model sees a 224 × 224 item crop; 720p leaves enough pixels for a bottle cap | Resolution in the specs |
| **Close focus ≤ 25 cm**, ideally fixed or manual focus | The item is 20–40 cm below the lens; autofocus "hunting" blurs photos and triggers false changes | Minimum focus distance; "fixed focus" or "manual focus" |
| **Manual exposure / white balance** possible | Auto exposure makes the empty floor drift (trigger) and differ from training photos | Settings in the vendor app, or ask the seller |
| **Field of view 70–80° diagonal** (≈ 63–72° horizontal), no fisheye | Must cover the chamber floor (see §2); fisheye lenses bend straight edges | Diagonal FOV in the specs |
| **1/4" tripod thread** or a clip that can be screwed down | Fixed mount: the camera must never move after the ROI is set | Photo of the base |
| Cable ≥ 1.5 m | Laptop next to the bin | — |
| Nice to have: privacy shutter, no microphone | KVKK: we never open the microphone, but a cover makes it visible | — |

## 2. Mount height and field of view

The camera must see the whole chamber floor. Needed horizontal field of view:

    FOV = 2 · atan( floor width / 2 / camera height )

| Floor width | Camera height 25 cm | 30 cm | 40 cm |
|---|---|---|---|
| 20 cm | 44° | 37° | 28° |
| 30 cm | 62° | 53° | 41° |
| 40 cm | 77° | 67° | 53° |

Webcams state the **diagonal** FOV; for a 16:9 picture the horizontal one is smaller
(60° → 53°, 70° → 63°, 78° → 70°). So a 70–80° webcam covers a 30 cm floor from 25 cm up,
a 60° one only from about 30 cm. Everything outside the floor is cut away by the ROI
anyway, so a bit too wide is fine; too narrow is not.

## 3. Light and floor

- One fixed, diffuse light (LED strip or ring) above the chamber; no daylight from outside.
  Turn it so it does not shine straight into the lens or make hard reflections on cans.
- Plain, light, matte floor (white / light grey board). Not mid-grey and not patterned:
  the trigger and the item crop look for brightness differences against the empty floor.
- Train and run with the same light. If the light changes, relearn the floor (`b` in
  `capture` / `preview`) and check the ROI.

## 4. Setting it up

```
smartbin cameras
smartbin preview --camera N
smartbin doctor
```
1. `smartbin cameras` with and without the webcam plugged in → its index `N`. Put it in
   `configs/local.yaml`: `camera: index: N`.
2. Empty bin, LED on: `smartbin roi --auto --camera N` finds the floor and saves the ROI
   (`docs/roi_setup.md`). Check with `smartbin preview --camera N` (or drag it by hand, `s` to save).
   `b` with the empty chamber, then put items in: the label must follow the yellow item box.
3. Lock the automatic settings once the light is final (`configs/local.yaml`, see
   `camera:` in `src/smartbin_vision/default.yaml`), e.g. on Windows:
   ```yaml
   camera:
     index: 1
     auto_exposure: false
     exposure: -6
     auto_white_balance: false
     white_balance: 4500
     autofocus: false
     focus: 30
   ```
   The log says for each control whether the camera accepted it. macOS ignores most of
   these: there, use the vendor's app to fix exposure / focus, or test on the Windows PC.
4. Re-check with `smartbin preview` (empty floor stays `floor empty`, items are found) and
   then `smartbin livetest`.

A loose cable does not stop the program: the camera is reopened up to 5 times
(`camera.reconnect_tries`). If it stays away, `smartbin run` stops with
"camera lost - check the USB cable".
