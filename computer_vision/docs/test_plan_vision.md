# Test plan input — vision subsystem (for the requirements / test team)

What to measure for the vision part, how, and the pass value. Everything below can be run
without the backend or the Arduino. Status 5 Dec 2026.

## 1. Metrics and pass values

| # | Metric | Definition | Pass value | How it is measured |
|---|---|---|---|---|
| V1 | Accuracy on own test items | right labels / items, own bin photos never used in training | ≥ 90 % | `smartbin evaluate --source own` |
| V2 | Live "safe" rate | (right + `uncertain`) / items dropped in the bin | ≥ 90 % (18/20) | `smartbin livetest --items 20` |
| V3 | Confident wrong metal | metal item that gets a confident non-metal label | 0 | livetest report |
| V4 | Wrong gate on vision alone | non-plastic item labelled `plastic` with confidence ≥ threshold | ≤ 1 per 20 items | livetest report (plastic is the only gate opened on vision alone) |
| V5 | `uncertain` rate | `uncertain` / items | ≤ 25 % (too many = sensor/default rule does all the work) | livetest report |
| V6 | Latency | photo → JSON message (`latency_ms`) | every item < 1000 ms | livetest report (median + max) |
| V7 | Missed / double items | items with no message, or two messages for one item | 0 in 20 | count during the live test |
| V8 | Per-class recall | right / items of that class (paper, plastic, metal) | each ≥ 85 % | `evaluate` report (`models/eval/report.json`) |
| V9 | Privacy: face in view | person leans over the bin with the face in the camera view | no photo taken, no image stored | manual check + `runtime/` folder empty of faces |
| V10 | Dark chamber | lid closed / LED off | no message, one "too dark" warning | manual check |

## 2. Live test procedure (V2–V7)

1. Bin in its final place, LED on, camera fixed. `smartbin doctor` → face guard ON.
2. 20 items **not used for training photos**: about 7 paper, 7 plastic, 6 metal; include
   hard ones (bottle caps, crushed can, clear plastic, crumpled paper).
3. `smartbin livetest --camera <index> --items 20`.
4. Drop one item, hands out of the view, wait for the result, press the true class
   (`p` paper, `l` plastic, `m` metal), take the item out.
5. Stopped half-way? `smartbin livetest --resume`. Report without a camera:
   `smartbin livetest --report` → table, the pass/fail lines, CSV in `runtime/livetest/`.
6. Afterwards `smartbin purge` (deletes all runtime images).

## 3. Current numbers (for comparison)

| Metric | Value | Where |
|---|---|---|
| Public test split, top-1 | 95.5 % (n = 1,302) | `models/eval/report.json` |
| Public test, live rule | right 83.1 %, `uncertain` 15.6 %, confident wrong 1.3 % | progress report §5 |
| Mock-bin live test | 10/11 right or `uncertain` (11 of 20 items); `uncertain` 36 % (V5 not met) | `runtime/livetest/` |
| Latency (live) | median ~20 ms, max 143 ms | livetest report |
| V1 own test items | **not measured yet** (own dataset not collected) | — |

## 4. System-level tests that involve vision (with backend / Arduino)

| Test | Expected |
|---|---|
| Metal item, sensor triggers, vision says `plastic` | metal gate (sensor wins) |
| Metal item, sensor triggers, vision `uncertain` | metal gate |
| Plastic item, vision `plastic` ≥ 0.90, no sensor | plastic gate |
| Any item, vision `uncertain`, no sensor | default bin (paper) |
| Vision process stopped / TCP down | backend uses sensor + default rule, logs "no vision" |

Sorting rule and message format: `docs/backend_contract.md`.
