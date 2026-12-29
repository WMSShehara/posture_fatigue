"""Wireless link tests (Plux EMG over Bluetooth): sample loss, real rate, jitter.

The IMU is on a USB cable, so its numbers are a wired reference
(expected: no loss in any condition).

Record each condition with both programs running, named like:
    OpenSignals file : data/raw/emg_LINK_T3_r2.txt     (test T3, repeat 2)
    IMU logger tag   : python imu_logger.py LINK_T3_r2
Then:
    python link_test.py

Writes data/results/link_tests_all.csv (every recording),
       data/results/link_tests_summary.csv (mean and range per test)
       data/results/link_tests.png
"""
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RAW_DIR, RESULTS_DIR, load_imu, load_opensignals

CONDITIONS = {
    "T1": "1 m, facing", "T2": "3 m, facing", "T3": "5 m, facing", "T4": "10 m, facing",
    "T5": "1 m, back to PC", "T6": "3 m, back to PC", "T7": "1 m, Wi-Fi traffic",
}

rows = []
for emg_path in sorted(glob.glob(os.path.join(RAW_DIR, "emg_LINK_*.txt"))):
    tag = os.path.basename(emg_path)[4:-4]
    m = re.match(r"LINK_(T\d+)_r(\d+)", tag)
    if not m:
        continue
    row = {"tag": tag, "test": m.group(1), "repeat": int(m.group(2)),
           "condition": CONDITIONS.get(m.group(1), "")}
    E = load_opensignals(emg_path)
    dur = E["t"][-1]
    row.update(emg_loss_pct=100 * E["lost"] / E["expected"],
               emg_rate_hz=(E["expected"] - E["lost"]) / dur, emg_nominal_hz=E["fs"])
    imus = [p for p in glob.glob(os.path.join(RAW_DIR, f"imu_{tag}_*.csv")) if not p.endswith("_events.csv")]
    if imus:
        I = load_imu(sorted(imus)[-1])
        row.update(imu_loss_pct=100 * I["lost"] / I["expected"],
                   imu_rate_hz=len(I["t"]) / (I["t"][-1] - I["t"][0]),
                   imu_jitter_ms=I["jitter_ms"], imu_arrival_p99_ms=I["arrival_p99_ms"])
    rows.append(row)

if not rows:
    raise SystemExit("No data/raw/emg_LINK_T*_r*.txt files found.")
os.makedirs(RESULTS_DIR, exist_ok=True)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(RESULTS_DIR, "link_tests_all.csv"), index=False)
num = [c for c in df.columns if c.endswith(("_pct", "_hz", "_ms"))]
summ = df.groupby(["test", "condition"])[num].agg(["mean", "min", "max"]).round(3)
summ.to_csv(os.path.join(RESULTS_DIR, "link_tests_summary.csv"))
print(df.groupby(["test", "condition"])[num].mean().round(3))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
g = df.groupby("test")
labels = [f"{t}\n{CONDITIONS.get(t, '')}" for t in g.groups]
for i, col in enumerate(["emg_loss_pct", "imu_loss_pct"]):
    if col in df:
        mean, lo, hi = g[col].mean(), g[col].min(), g[col].max()
        ax[i].bar(range(len(mean)), mean, yerr=[mean - lo, hi - mean], capsize=4, color="#5b8def")
        ax[i].set_xticks(range(len(mean)))
        ax[i].set_xticklabels(labels, fontsize=7)
        ax[i].set_ylabel("Sample loss (%)")
        ax[i].set_title("EMG (Plux, Bluetooth)" if i == 0 else "IMU (ESP32, USB cable, reference)")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "link_tests.png"), dpi=130)
print(f"\nSaved tables and figure in {RESULTS_DIR}/")
