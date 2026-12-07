# Smart Recycling Bin — Arduino Uno firmware

**English** | [Türkçe](README.tr.md)

Arduino Uno R3 (CH340) reads the sensors and drives the two gate servos; the laptop
(`backend/`) decides which bin an item goes to. Wiring, power rules and the pin map are in
the build plan *"Akıllı Geri Dönüşüm Kutusu — Elektronik Yapım Planı"* (2 Dec 2026).

## Sketches

| Folder | Build-plan step | What it checks |
|---|---|---|
| `01_buzzer/` | 1 | buzzer on D8 beeps once a second (the MH-FMD module is a **passive** buzzer, driven with `tone()`) |
| `02_ultrasonic/` | 2 | the three HC-SR04 print cm; note the empty-bin distance |
| `03_servo/` | 4 | one MG996R sweeps; type an angle to find the closed / open angles |
| `04_metal_sensor/` | 5 | LJ12A3 via diode on D2 prints `METAL` / `clear` |
| `smartbin/` | 6 | **the real firmware**: everything together + serial protocol |

Do them in this order, one part at a time, on the breadboard. Each one must work before
the next part is wired. Then open `smartbin/smartbin.ino`, fill in the constants under
`tuning` (gate angles from step 3, `EMPTY_CM` / `FULL_CM` from step 2) and upload it.

What has been tried on the real hardware so far: [TEST_LOG.md](TEST_LOG.md).

## Upload

1. Arduino IDE 2 (installed). Board: **Tools → Board → Arduino Uno**. Port: **Tools → Port**
   (no port → install the CH340 driver, try another USB cable).
2. **Sketch → Include Library → Manage Libraries… → "Servo"** (by Arduino) → Install.
3. **File → Open** → the `.ino` file → **Upload**. Serial Monitor at **9600 baud**.

Command-line check without the IDE (uses the CLI shipped inside the IDE):
```powershell
& "$env:LOCALAPPDATA\Programs\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe" compile --fqbn arduino:avr:uno firmware\smartbin
```

## Serial protocol (contract with `backend/arduino_link.py`)

9600 baud, one line per message, `\n` terminated.

| Direction | Line | Meaning |
|---|---|---|
| Arduino → laptop | `READY` | reset finished |
| Arduino → laptop | `SENSOR,METAL` | inductive sensor saw metal; the metal gate opens on its own |
| Arduino → laptop | `DOLULUK,<m>,<p>,<k>` | fill level of the metal / plastic / paper bin, whole percent 0–100, every 2 s |
| Arduino → laptop | `OK,<cmd>` | command accepted (ignored by the backend, handy in the monitor) |
| laptop → Arduino | `P` | open the plastic gate |
| laptop → Arduino | `K` | paper: beep only, the item slides to the end of the ramp |
| laptop → Arduino | `M` | open the metal gate (manual test only; the backend never sends it) |

The backend parses `DOLULUK` values as **integers in percent**, so the firmware converts
the cm reading itself (`EMPTY_CM` = 0 %, `FULL_CM` = 100 %). The build-plan's draft sketch
sent raw cm; this one replaces it. Gate timing is non-blocking, so a command that arrives
while a gate is open is queued and run when the gate closes; two gates never move at once.

## Test with the laptop

Close the IDE Serial Monitor first (one program per port).

```powershell
python firmware\tools\serial_console.py COM3
```
Type `P`, `K` or `M` + Enter; watch `READY`, `DOLULUK,...` and `SENSOR,METAL` arrive.
Or let the backend's own serial class (`backend/arduino_link.py`, unchanged) talk to the board,
no camera or model needed:
```powershell
python firmware	oolsackend_link_check.py COM3
```
Then the whole chain (camera → classifier → backend → Arduino):
```powershell
python -m backend.main --port COM3
```
