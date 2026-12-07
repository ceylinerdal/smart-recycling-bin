"""Talk to the Arduino by hand, without the camera or the backend.

    python firmware/tools/serial_console.py COM3

Prints every line the Arduino sends (READY, SENSOR,METAL, DOLULUK,..., OK,...).
Type P, K or M and press Enter to send a command; Ctrl+C quits.
Close the Arduino IDE Serial Monitor and the backend first: one program per port.
"""

from __future__ import annotations

import sys
import threading
import time

import serial


def reader(conn: serial.Serial) -> None:
    while True:
        raw = conn.readline()
        if raw:
            print("<-", raw.decode("utf-8", errors="ignore").strip())


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    port = sys.argv[1]
    baud = int(sys.argv[2]) if len(sys.argv) > 2 else 9600
    conn = serial.Serial(port, baud, timeout=0.5)
    time.sleep(2)  # the Uno resets when the port opens
    threading.Thread(target=reader, args=(conn,), daemon=True).start()
    print(f"connected to {port} @ {baud}; type P / K / M + Enter")
    try:
        for line in sys.stdin:
            cmd = line.strip().upper()
            if cmd:
                conn.write(f"{cmd}\n".encode())
                print("->", cmd)
    except KeyboardInterrupt:
        pass
    finally:
        conn.close()


if __name__ == "__main__":
    main()
