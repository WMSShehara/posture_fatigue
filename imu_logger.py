"""IMU logger: reads the ESP32 USB serial stream and saves it.

Usage:
    python imu_logger.py P01_S1            # uses PORT below
    python imu_logger.py P01_S1 COM7       # or give the port

ESP32 lines must be: seq,millis,ax,ay,az,gx,gy,gz

While it runs, type ONE letter + Enter to mark the start of a block:
    y sync gesture   r rest        a arm-hold   t typing
    u upright        s slouched    n neutral    m MVC trial
    x end of block   z re-zero ESP32 angle      f toggle ESP32 feedback LED
Ctrl+C stops and saves.
"""
import csv
import os
import sys
import threading
import time
from datetime import datetime

import serial

from common import EVENT_KEYS, RAW_DIR, ensure_dirs

PORT = "/dev/cu.usbserial-1410"      # <-- ESP32 USB port (Arduino IDE > Tools > Port)
BAUD = 115200      # must match Serial.begin() in the sketch


def key_reader(events, ser, stop):
    while not stop.is_set():
        try:
            k = input().strip().lower()
        except EOFError:
            return
        if not k:
            continue
        k = k[0]
        if k in ("z", "f"):
            ser.write(k.encode())
            print(f"  -> sent '{k}' to ESP32")
        elif k in EVENT_KEYS:
            events.append((time.time(), EVENT_KEYS[k]))
            print(f"  [{datetime.now():%H:%M:%S}] marker: {EVENT_KEYS[k]}")
        else:
            print("  unknown key; use y r a t u s n m x z f")


def main(tag, port):
    ensure_dirs()
    fname = os.path.join(RAW_DIR, f"imu_{tag}_{datetime.now():%Y%m%d_%H%M%S}.csv")
    ser = serial.Serial(port, BAUD, timeout=1)
    time.sleep(2)
    ser.reset_input_buffer()

    events, stop = [], threading.Event()
    threading.Thread(target=key_reader, args=(events, ser, stop), daemon=True).start()

    print(f"Logging {tag} -> {fname}")
    print("Type a letter + Enter for markers (y r a t u s n m x). Ctrl+C to stop.")
    n = lost = bad = 0
    last_seq = None
    t_stat = time.time()
    with open(fname, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pc_time", "seq", "millis", "ax", "ay", "az", "gx", "gy", "gz"])
        try:
            while True:
                line = ser.readline().decode(errors="ignore").strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) != 8:
                    bad += 1
                    continue
                try:
                    seq = int(parts[0])
                except ValueError:
                    bad += 1
                    continue
                if last_seq is not None and seq > last_seq + 1:
                    lost += seq - last_seq - 1
                last_seq = seq
                w.writerow([f"{time.time():.4f}", *parts])
                n += 1
                if time.time() - t_stat >= 5:
                    rate = n / (time.time() - t_stat)
                    print(f"  {rate:5.1f} Hz | lost so far {lost} | bad lines {bad}")
                    n, t_stat = 0, time.time()
                    f.flush()
        except KeyboardInterrupt:
            pass
    stop.set()
    ser.close()
    if events:
        evname = fname.replace(".csv", "_events.csv")
        with open(evname, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pc_time", "label"])
            for t, lab in events:
                w.writerow([f"{t:.4f}", lab])
        print(f"Saved {len(events)} markers -> {evname}")
    print(f"Saved: {fname}  (lost samples: {lost})")


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "test"
    port = sys.argv[2] if len(sys.argv) > 2 else PORT
    main(tag, port)
