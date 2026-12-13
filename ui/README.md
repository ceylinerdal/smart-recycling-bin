# Smart Recycling Bin UI

The laptop display shows which bin the backend selected for each item. It supports paper, plastic and metal, with an on-screen status LED and optional sound.

## Run the display

The UI uses Python 3.7 or later and the Python standard library. Use a browser with JavaScript enabled.

1. Start the project backend on the laptop.
2. Open a second terminal in the repository root, where `ui/`, `backend/` and `computer_vision/` sit side by side.
3. Run `py ui/server.py` on Windows or `python3 ui/server.py` on macOS or Linux.
4. Open [http://127.0.0.1:8765/live](http://127.0.0.1:8765/live) on the same laptop. Keep the terminal open while the display is in use.

Select **Sound off** to enable tones. Use the full-screen button to expand the display. Press `Ctrl+C` in the UI terminal to stop the server.

## What to expect

| Screen | Meaning |
| --- | --- |
| **Insert an item** | The bin is ready. Insert one item at a time. |
| **Analyzing item** | The camera has classified the item and the UI is waiting for the backend's decision. |
| **Paper bin**, **Plastic bin** or **Metal bin** | The selected bin stays on screen for seven seconds unless a new event arrives. |
| **Check result** | The material was unclear or the sensor did not confirm the camera's metal prediction. The display explains the backend's choice. |
| **Still waiting for a result** | The decision has taken 15 seconds. Wait for the result before inserting another item. |

If the metal sensor responds late, the backend can update the same sorting record. For example, **Paper bin** changes to **Metal bin** when the backend sets `final_bin` to `metal` and `reason` to `sensor_metal_late`. The display updates automatically.

## Check the connection

The browser requests the latest status from [`/api/status`](http://127.0.0.1:8765/api/status). The local server reads the camera log and opens the backend database in read-only mode.

| Symptom | What to check |
| --- | --- |
| **Reconnecting** | Check that the backend has created `backend/data/smartbin.db` and its `sorts` table. The UI retries automatically. |
| Results appear without an analysis step | Check that the camera is writing to `computer_vision/runtime/results.jsonl`. A fast decision can also arrive before the next screen update. |

If the team stores these files elsewhere, pass their paths to the UI server with `--db` and `--vision-log`. Use `--port` to change the default port and open the address printed in the terminal.
