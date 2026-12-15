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
| `05_voltcheck/` | 3 | A0 reads the LM2596 output when there is no multimeter; expect 5.0 ± 0.2 V (0–5 V only, never the 12 V side) |
| `smartbin/` | 6 | **the real firmware**: everything together + serial protocol |

Do them in this order, one part at a time, on the breadboard. Each one must work before
the next part is wired. Then open `smartbin/smartbin.ino`, fill in the constants under
`tuning` (gate angles from step 4, `EMPTY_CM` / `FULL_CM` from step 2) and upload it.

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

## Breadboard wiring (final assembly)

Three power lines and one common ground (build plan p. 3). The parts on hand: LM2596 module
**fixed 5 V / 3 A** (no trimmer, nothing to adjust), DC-005 jack module with screw terminals,
1N4007 diodes, 1000 µF / 25 V capacitors, 830-hole breadboard.

| Breadboard rail | Carries | Fed by |
|---|---|---|
| top **+** (red line) | servo 5 V | LM2596 **OUT+**; 1000 µF across top + / − (long leg on +, striped side on −) |
| top **−** (blue line) | GND | LM2596 **OUT−** |
| bottom **+** | Arduino 5 V | Arduino **5V** pin |
| bottom **−** | GND | Arduino **GND** pin |
| none | 12 V | stays on the screw terminals: jack **+** → LM2596 **IN+**, jack **−** → LM2596 **IN−** |

One jumper joins top − and bottom − (common GND). If the red/blue line of a rail is broken
in the middle, bridge the two halves. 12 V never touches a rail or an Arduino pin.

| Part | Wires | Goes to |
|---|---|---|
| Servo 1, metal lid (MG996R) | red / brown / orange | top + / top − / **D9** |
| Servo 2, plastic lid | red / brown / orange | top + / top − / **D10** |
| LJ12A3 metal sensor | brown / blue | jack **+** terminal (12 V, next to the LM2596 wire) / top − |
| LJ12A3 metal sensor | black (signal) | 1N4007 **striped end**; the diode's other end → **D2** |
| HC-SR04 #1, metal bin | Vcc / Gnd / Trig / Echo | bottom + / bottom − / **D4** / **D5** |
| HC-SR04 #2, plastic bin | Vcc / Gnd / Trig / Echo | bottom + / bottom − / **D6** / **D7** |
| HC-SR04 #3, paper bin | Vcc / Gnd / Trig / Echo | bottom + / bottom − / **D11** / **D12** |
| MH-FMD buzzer | VCC / GND / I/O | bottom + / bottom − / **D8** |

Plug in the USB first, then the 12 V adapter; unplug both before touching a wire. The 5 V
half (bottom rails: three HC-SR04 + buzzer) runs on its own with `smartbin` and needs no
screwdriver; the 12 V half (servos, metal sensor) needs the screw terminals.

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
The three HC-SR04 are read one per `loop()` pass (≤ 30 ms each), so a command never waits for a
whole sweep. Each bin has its own beep tone (metal 2500 Hz, plastic 1800 Hz, paper 1200 Hz).

Slides and speaker notes for the firmware part of the 29 Dec presentation: [docs/sunum_firmware.tr.md](docs/sunum_firmware.tr.md).

## Test with the laptop

Close the IDE Serial Monitor first (one program per port).

```powershell
python firmware\tools\serial_console.py COM3
```
Type `P`, `K` or `M` + Enter; watch `READY`, `DOLULUK,...` and `SENSOR,METAL` arrive.
Or let the backend's own serial class (`backend/arduino_link.py`, unchanged) talk to the board,
no camera or model needed:
```powershell
python firmware\tools\backend_link_check.py COM3
```
Then the whole chain (camera → classifier → backend → Arduino):
```powershell
python -m backend.main --port COM3
```
