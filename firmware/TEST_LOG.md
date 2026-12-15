# Bench test log / Masa testi günlüğü

Each build-plan step is logged here once it has been tried on the real hardware.
Her yapım-planı adımı gerçek donanımda denendikçe buraya işlenir.

| Date | Step | Part | Wiring | Result |
|---|---|---|---|---|
| 2026-12-07 | 0 | Arduino Uno R3 (CH340) | USB, COM3 | Blink / fast blink OK, upload works with the IDE's arduino-cli |
| 2026-12-07 | 1 | MH-FMD buzzer module | VCC→5V, GND→GND, I/O→D8 | OK. Module is a **passive** buzzer behind a low-level-trigger transistor; plain HIGH/LOW gives only a click, `tone(8, 2000)` gives a loud beep. `01_buzzer` and `smartbin` switched to `tone()`. |
| 2026-12-08 | 2 | HC-SR04 #1 (metal bin) | Vcc→5V, Gnd→GND, Trig→D4, Echo→D5 | OK. Free: ~299 cm, hand at ~10 cm: 6.4–9.1 cm |
| 2026-12-08 | 2 | HC-SR04 #2 (plastic bin) | same cables, Trig→D6, Echo→D7 | OK. Room object: 57 cm, hand: 7.0–8.3 cm |
| 2026-12-08 | 2 | HC-SR04 #3 (paper bin) | same cables, Trig→D11, Echo→D12 | OK. Hand: 8.8–10.8 cm |
| 2026-12-15 | 6 (code) | `smartbin.ino` f23be77 | buzzer on D8 | Non-blocking fill readings + per-bin tones, run on the board: `READY`, `DOLULUK` still exactly every 2.00 s, `K`→`OK,K`, `P`→`OK,P` via the backend's `ArduinoLink`, no false metal; the three tones (K low, P middle, M high) heard and told apart. (No HC-SR04 connected → 0,0,0.) |
| 2026-12-13 | 3 (parts) | LM2596, DC-005 jack, 1N4007, 1000 µF, breadboard | — | Parts arrived. LM2596 is the **fixed 5 V / 3 A** module (no trimmer, reverse-input protection), so no adjustment; no multimeter, so `05_voltcheck` (A0) will confirm the 5 V rail. Screw terminals need a small flat screwdriver (not on hand yet). |
| 2026-12-08 | 6–7 (partial) | `smartbin.ino` + backend serial class | HC-SR04 #3 on D11/D12 only, buzzer unpowered, no servos | OK. `tools/backend_link_check.py` with the backend's `ArduinoLink`: `READY`, `DOLULUK,0,0,90` every 2 s (hand at ~10 cm → 90 %), `K`→`OK,K`, `P`→`OK,P`, no false `SENSOR,METAL` with D2 floating. Protocol matches the backend. |

Notes / Notlar

- The Uno has a single 5V pin, so the sensors were tested one at a time with the buzzer's VCC unplugged.
  A breadboard (830 holes) and male-male jumpers are needed before more than one 5 V part can be wired at once.
  Uno'da tek 5V pini var; sensörler buzzerın VCC'si çıkarılarak tek tek denendi. Birden fazla 5 V parçayı aynı
  anda bağlamak için breadboard (830 delik) ve erkek-erkek jumper gerekiyor.
- Readings wobble by 1–2 cm; the firmware converts to percent and takes a 3-sample median, so this is fine.
  Okumalar 1–2 cm oynuyor; yazılım yüzdeye çevirip 3'lü medyan aldığı için sorun değil.
- `EMPTY_CM` / `FULL_CM` in `smartbin.ino` are still the defaults (30 / 5 cm); measure them on the real bins.
  `smartbin.ino` içindeki `EMPTY_CM` / `FULL_CM` hâlâ varsayılan (30 / 5 cm); gerçek kutularda ölçülecek.

Next / Sırada: step 3 power (12 V adapter → DC jack → LM2596 IN; confirm OUT = 5 V with `05_voltcheck` before
any servo is connected), step 4 MG996R servos on D9 / D10, step 5 LJ12A3 metal sensor via diode on D2.
Full rail / pin table: README.md → "Breadboard wiring".
