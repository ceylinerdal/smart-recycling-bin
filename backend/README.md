# Smart Recycling Bin — Backend

Backend and integration subsystem for P02 Smart Recycling Bin (owner: Tolgahan).
It combines the camera result and the metal sensor into one sorting decision, tells the
Arduino which gate to open, and logs every sort and every fill-level reading to SQLite.

```
camera ──> computer_vision (label) ──┐
                                     ├──> backend: decide ──> Arduino (P / K)
Arduino (SENSOR,METAL / DOLULUK) ────┘        │
                                              └──> SQLite: sorts, fill_levels
```

## Setup (once)

From the repository root:

```bash
pip install -r computer_vision/requirements.txt
pip install -r backend/requirements.txt
```

The vision model is not in git. Ask Berkay for `classifier.onnx` and put it here:

```
computer_vision/models/classifier.onnx
computer_vision/models/classifier.json   (already in the repo)
```

## Run

Always from the repository root.

```bash
python -m backend.main --port COM3 --with-ui    # demo: camera + Arduino + live UI + dashboard, one terminal
python -m backend.main --port COM3              # camera + real Arduino (Windows port name)
python -m backend.main                          # camera + fake Arduino, no hardware needed
python -m backend.main --sensor-metal           # fake Arduino that always reports metal
python -m backend.main --port COM3 --test-mode  # asks the true label after each sort
python -m backend.main --port COM3 --tcp        # vision runs on its own (see "Vision over TCP")
python -m backend.main --export-csv backend/data/sorts.csv   # export sorts, print metrics, exit
python -m pytest backend/tests -q               # tests, no hardware needed
```

| Option | Default | Meaning |
|---|---|---|
| `--port` | none (fake Arduino) | Arduino serial port, e.g. `COM3` or `/dev/ttyUSB0` |
| `--baud` | 9600 | must match the firmware |
| `--db` | `backend/data/smartbin.db` | SQLite database (default is fixed to the backend folder, whatever folder you start from; `ui/server.py` reads the same file) |
| `--folder` | none | replay photos instead of the camera |
| `--test-mode` | off | after each sort, type `p` / `l` / `m` / `x` (paper, plastic, metal, skip) |
| `--export-csv` | none | write all sorts to a CSV file and print the metrics, then exit |
| `--tcp [PORT]` | off (5055 when given) | take vision results over TCP instead of running the camera here |
| `--with-ui` | off | also start `ui/server.py` (http://127.0.0.1:8765/live) and `dashboard/server.py` (http://127.0.0.1:8766/dashboard) on the same database and open them in the browser; Ctrl+C stops all three |

### Vision over TCP

By default the backend runs the camera pipeline in its own process (contract option A).
With `--tcp` it is the server of contract option B instead: it listens on `127.0.0.1:5055`
and vision runs as a separate program, for example to keep its preview window open:

```bash
python -m backend.main --port COM3 --tcp --with-ui    # terminal 1, repository root
cd computer_vision && smartbin run --tcp --port 5055 --show    # terminal 2
```

Each JSON line is checked (`item_id`, `label`, `confidence` must be there); a bad line is
logged and skipped, the connection stays open. Vision does not queue results: if the
backend is not running, the item is lost (still in `computer_vision/runtime/results.jsonl`),
so start the backend first.

Close the Arduino IDE Serial Monitor first: only one program can use the port.
Logs go to the console and `backend/logs/backend.log`.
`python -m backend.seed_db` writes a sample database (`backend/data/sample_smartbin.db`)
for trying things without hardware.

## Decision rule

Agreed with vision in `computer_vision/docs/backend_contract.md` §3:

| Metal sensor | Vision label | Bin | Arduino command |
|---|---|---|---|
| metal | anything | metal | none (the metal gate opens on its own) |
| no metal | `plastic` | plastic | `P` |
| no metal | `metal` | paper, logged as a mismatch | `K` |
| no metal | `paper` / `uncertain` | paper | `K` |

If `P` cannot be sent (Arduino disconnected), the plastic gate stays shut and the item
slides on into the paper bin: the row is logged as `paper` with
`reason = plastic_command_not_sent`, and the camera's label is kept in `vision_label`.

### Timing (tune on the real ramp)

In `backend/config.py`:

- `sensor_wait_seconds` (1.0): after a camera result, how long the backend waits for
  `SENSOR,METAL` before deciding. Measure how long an item takes to slide from the camera
  past the metal sensor and set this a little above it.
- `late_metal_window_seconds` (2.0): a metal signal that arrives this soon after the wait
  ended still belongs to that item. The sort is corrected to the metal bin
  (`reason = sensor_metal_late`) and the log warns. If you see this warning often, raise
  `sensor_wait_seconds`.

- `early_metal_window_seconds` (0.3): a metal signal that arrives this long *before* the
  camera result (the item reached the sensor before vision answered) also belongs to that
  item. It stays one row: the camera result is added to the row the sensor started.

A metal signal with no camera result (for example when the face guard dropped the frames)
is logged on its own (`reason = sensor_metal_no_vision`).

If handling one item or one Arduino line fails (for example "database is locked"), the
error is logged with its traceback and the backend goes on with the next one; the camera
pipeline and the serial reading keep running. Database writes from the serial thread,
the camera thread and the test-mode label prompt are serialised with one lock.

The serial protocol with the Arduino is in `firmware/README.md`.

## Database

SQLite file `backend/data/smartbin.db`, two tables:

- `sorts`: one row per item: time, vision label, confidence and per-class probabilities,
  model version, metal sensor result, final bin, reason, mismatch flag, the true label
  if it was entered in `--test-mode`, and `response_ms` (below).
- `fill_levels`: metal / plastic / paper bin fill in percent, from the Arduino's `DOLULUK`
  messages (about every 2 s).

`--export-csv` prints the metrics: accuracy and wrong-gate rate (only sorts with a true
label count), how often vision and the metal sensor agreed, and the response time.

### Response time

Every sort with a camera result gets `response_ms`, logged automatically:

```
response_ms = vision latency_ms (item seen -> label)
            + backend time (label received -> metal-sensor wait -> command sent to the Arduino)
```

It is also printed in each log line (`response=1040ms`). The metrics show the median,
the maximum and `within_2s_rate`, the share of sorts at or under the project target of
2 s. Sorts from the metal sensor alone have no camera result and no `response_ms`.
Most of the backend time is the metal-sensor wait (`sensor_wait_seconds`). The time the
gate servo takes to move after the command is not included.
Databases made before this column existed get it added on the next start; their old rows
stay empty.

## Files

| File | What it does |
|---|---|
| `main.py` | entry point, `SmartBinController` (vision result → decision → Arduino → log) |
| `decision.py` | the sorting rule above |
| `arduino_link.py` | serial link: reads `SENSOR,METAL` / `DOLULUK`, sends `P` / `K`, reconnects |
| `vision_tcp.py` | `--tcp`: JSON-lines server for vision results (contract option B) |
| `fake_arduino.py` | stand-in Arduino for running without hardware |
| `storage.py` | SQLite tables, metrics, CSV export |
| `config.py` | timings and paths |
| `seed_db.py` | sample database |
| `tests/` | tests, run with `python -m pytest backend/tests -q` |
