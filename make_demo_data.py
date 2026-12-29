"""Create SIMULATED raw files so you can test the whole pipeline today.

Usage:
    python make_demo_data.py          # writes into data/raw/ (demo files start with D)

Simulates 3 people (D01-D03): calibration, S1, S2, S3 and two link tests,
in the exact formats of OpenSignals and imu_logger.py, including markers,
the 3-shrug sync gesture, a random start delay between the two programs,
and a few lost samples. Fatigue = higher EMG amplitude and lower frequency
in later sessions. Delete the D* files before collecting real data.
"""
import json
import os

import numpy as np
from scipy.signal import butter, lfilter

from common import RAW_DIR, ensure_dirs

rng = np.random.default_rng(1)
FS, FSI = 1000, 100
T0 = 1_767_780_000.0   # some Unix time


def emg_noise(n, amp, fc):
    b, a = butter(2, [20 / 500, fc / 500], btype="band")
    return amp * lfilter(b, a, rng.standard_normal(n))


def write_session(tag, plan, fatigue=0.0, emg_lost=0.0005, imu_lost=0.001):
    """plan: list of (label, duration_s, emg_level_mV, flex_deg)."""
    # timeline in "true" seconds; the 3-shrug sync at start and end
    segs = [("pre", 6, 0.003, 0), ("sync", 5, None, 0)] + plan + [("sync", 5, None, 0), ("post", 2, 0.003, 0)]
    total = sum(s[1] for s in segs)
    n = int(total * FS)
    t = np.arange(n) / FS
    level = np.zeros(n)
    flex = np.zeros(int(total * FSI))
    events, shrugs = [], []
    pos = 0.0
    for lab, dur, lev, fl in segs:
        i0, i1 = int(pos * FS), int((pos + dur) * FS)
        j0, j1 = int(pos * FSI), int((pos + dur) * FSI)
        if lab == "sync":
            level[i0:i1] = 0.003
            for k in range(3):
                shrugs.append(pos + 0.5 + k)
                level[int((pos + 0.5 + k) * FS):int((pos + 0.8 + k) * FS)] = 0.25
            events.append((pos - 0.5, "sync"))
        else:
            # slow wander of activity
            wander = 1 + 0.3 * np.sin(np.linspace(0, dur / 7, i1 - i0) + rng.uniform(0, 6))
            level[i0:i1] = lev * wander if lev else 0.003
            flex[j0:j1] = fl + 3 * np.sin(np.linspace(0, dur / 20, j1 - j0)) + np.convolve(rng.normal(0, 1, j1 - j0), np.ones(50) / 50 * 3, 'same')
            if lab not in ("pre", "post"):
                events.append((pos, lab))
        pos += dur
    events.append((pos - 7, "end"))  # before end sync
    fc = 300 - 60 * fatigue
    emg = np.column_stack([emg_noise(n, 1, fc) * level * (1 + 0.4 * fatigue),
                           emg_noise(n, 1, fc) * level * 0.9 * (1 + 0.4 * fatigue)])
    adc = np.clip((emg / 1000 * 1000 / 3.0 + 0.5) * 65536, 0, 65535).astype(int)
    keep = rng.random(n) > emg_lost
    nseq = np.arange(n) % 16
    hdr = {"00:07:80:0F:30:00": {"sensor": ["EMG", "EMG"], "device name": "biosignalsplux",
                                  "column": ["nSeq", "DI", "CH1", "CH2"], "sampling rate": FS,
                                  "resolution": [16, 16], "label": ["CH1", "CH2"]}}
    with open(os.path.join(RAW_DIR, f"emg_{tag}.txt"), "w") as f:
        f.write("# OpenSignals Text File Format. Version 1\n")
        f.write("# " + json.dumps(hdr) + "\n# EndOfHeader\n")
        for k in np.where(keep)[0]:
            f.write(f"{nseq[k]}\t0\t{adc[k, 0]}\t{adc[k, 1]}\t\n")

    # IMU: starts 1-4 s after EMG (programs started by hand), PC clock = T0 + true time
    delay = rng.uniform(1, 4)
    ti = np.arange(int(delay * FSI), len(flex)) / FSI
    th = np.radians(flex[int(delay * FSI):])
    ax = np.cos(th) + rng.normal(0, 0.01, len(th))
    az = np.sin(th) + rng.normal(0, 0.01, len(th))
    ay = rng.normal(0, 0.01, len(th))
    gy = np.gradient(np.degrees(th), 1 / FSI) + rng.normal(0, 0.3, len(th)) + 0.8
    gx = rng.normal(0, 0.3, len(th))
    gz = rng.normal(0, 0.3, len(th))
    for s in shrugs:   # shrug = vertical jolt + small rotation
        m = (ti > s) & (ti < s + 0.3)
        ax[m] += 0.5 * np.sin(np.linspace(0, np.pi, m.sum()))
        gx[m] += 40 * np.sin(np.linspace(0, 2 * np.pi, m.sum()))
    keep_i = rng.random(len(ti)) > imu_lost
    pc = T0 + ti + 0.03 + np.abs(rng.normal(0, 0.008, len(ti)))   # BT delay + jitter
    fname = os.path.join(RAW_DIR, f"imu_{tag}_20270107_100000.csv")
    with open(fname, "w") as f:
        f.write("pc_time,seq,millis,ax,ay,az,gx,gy,gz\n")
        for k in np.where(keep_i)[0]:
            f.write(f"{pc[k]:.4f},{k},{int(5000 + ti[k] * 1000)},{ax[k]:.4f},{ay[k]:.4f},{az[k]:.4f},"
                    f"{gx[k]:.3f},{gy[k]:.3f},{gz[k]:.3f}\n")
    with open(fname.replace(".csv", "_events.csv"), "w") as f:
        f.write("pc_time,label\n")
        for et, lab in events:
            f.write(f"{T0 + et + rng.uniform(0, 0.5):.4f},{lab}\n")
    return delay


def main():
    ensure_dirs()
    for p in range(1, 4):
        P = f"D0{p}"
        base = 0.012 * (1 + 0.2 * p)
        cal = [("neutral", 30, 0.003, 0), ("mvc", 5, 0.3, 0), ("rest", 60, 0.003, 0),
               ("mvc", 5, 0.32, 0), ("rest", 60, 0.003, 0), ("mvc", 5, 0.29, 0), ("rest", 10, 0.003, 0)]
        write_session(f"{P}_CAL", cal)
        for s, fat in [("S1", 0.0), ("S2", 0.5), ("S3", 1.0)]:
            plan = [("rest", 60, 0.003, 0), ("armhold", 60, 0.08, 2), ("rest", 30, 0.003, 0),
                    ("typing", 300, base, 8 + 4 * fat)]
            if s == "S1":
                plan += [("rest", 30, 0.003, 0), ("upright", 120, base * 0.8, 3),
                         ("rest", 30, 0.003, 0), ("slouched", 120, base * 1.5, 25)]
            write_session(f"{P}_{s}", plan, fatigue=fat)
        print(f"{P}: CAL, S1, S2, S3 written")
    for tst, loss in [("T1", 0.0005), ("T4", 0.02)]:
        write_session(f"LINK_{tst}_r1", [("typing", 120, 0.012, 5)], emg_lost=loss, imu_lost=loss * 2)
    print(f"Demo files written to {RAW_DIR}/")


if __name__ == "__main__":
    main()
