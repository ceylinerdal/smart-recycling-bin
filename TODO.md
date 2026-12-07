# TODO — vision, last 3 weeks (8 – 27 Dec 2026)

Done so far: ONNX model (public test split 95.5 % top-1), live pipeline with face guard, item
trigger and early decision (~0.2 s per item), backend contract tested end to end with the
backend, report draft, handover note. Details: `docs/progress_report_vision.md`,
`docs/handover.md`.

Targets still to prove: **own test set ≥ 90 %**, **live test ≥ 18/20 distinct items right or
`uncertain`**, metal never a confident wrong label, < 1 s per item.

## Week 1 — 8–13 Dec (developer away, little computer time)
- [ ] Model `classifier.onnx` to the team Drive; link in the team README.
- [ ] Collect real waste: ~20 distinct items per class (list in the handover note), clean and dry.
- [ ] With Abla: camera height, LED position, light plain floor, metal sensor **after** the camera.
- [ ] With Eren & Zeynep: USB webcam in the bill of materials and ordered (`docs/webcam.md`).
- [ ] Ask Ceylin: exact dates of the final report, demo and jury.

## Week 2 — 14–20 Dec (main work)
- [ ] Bin (or mock bin) with webcam + fixed LED; `smartbin preview` → ROI on the floor only → `s`.
- [ ] `smartbin capture`: ≥ 60 photos per class in the bin (3–4 angles per item, `n` per item).
- [ ] `smartbin prepare` → `train` → `evaluate --source own` → `export` → `promote`.
- [ ] `smartbin livetest --items 20` with 20 **distinct**, named items; `smartbin purge` after.
- [ ] Full system test with backend + Arduino (Tolgahan, Gökdeniz, Ceylin); tune
      `sensor_wait_seconds` on the real ramp.
- [ ] Final numbers into the report, handover note and test plan; send to the team repo.

## Week 3 — 21–27 Dec (buffer + jury)
- [ ] Only if needed: more photos of the classes that still fail, retrain, re-test.
- [ ] Jury: 5-minute explanation of the vision subsystem + likely questions.
- [ ] Final report section.

## Decided / out of scope
- No 4th class (`other`): glass and food go to the paper bin; "future work" in the report.
- Laptop runs vision; no Raspberry Pi. Model stays MobileNetV3-Large.
