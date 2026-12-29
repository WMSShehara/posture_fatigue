"""Align EMG (OpenSignals .txt) and IMU (imu_logger CSV) on one clock.

Usage:
    python merge_sync.py P01_S1          # one recording
    python merge_sync.py --all           # every emg_*.txt in data/raw

Finds data/raw/emg_<TAG>.txt and the newest data/raw/imu_<TAG>_*.csv.
The 3-shrug sync gesture at the start and at the end is found in both
streams by cross-correlating their activity envelopes.

Writes to data/processed/:
    <TAG>_emg.csv     time_s + EMG channels in mV, at the EMG rate (1000 Hz)
    <TAG>_imu.csv     time_s + ax..gz, at 100 Hz, time in the EMG clock
    <TAG>_events.csv  your markers, time in the EMG clock
    <TAG>_sync.json   offsets, agreement, sample loss, jitter
EMG is NOT resampled to 100 Hz: fatigue analysis needs the full spectrum.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from scipy.signal import find_peaks

from common import (PROC_DIR, RAW_DIR, emg_filter, ensure_dirs, find_raw_pair,
                    load_events, load_imu, load_opensignals, moving_rms)

GRID = 100.0            # Hz, envelope rate used for matching
WIN_EMG_S = 60.0        # search window in the EMG file (start and end)
WIN_IMU_S = 40.0        # search window in the IMU file
AGREE_MS = 20.0


def robust_z(v):
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826 + 1e-12
    return (v - med) / mad


def emg_envelope(t, emg, fs):
    x = emg_filter(emg, fs)
    env = sum(moving_rms(x[:, c], fs, 0.05) for c in range(x.shape[1]))
    tg = np.arange(t[0], t[-1], 1 / GRID)
    return tg, np.interp(tg, t, env)


def imu_envelope(t, df):
    a = df[["ax", "ay", "az"]].to_numpy()
    g = df[["gx", "gy", "gz"]].to_numpy()
    jerk = np.r_[0, np.sqrt((np.diff(a, axis=0) ** 2).sum(axis=1))]
    gmag = np.sqrt(((g - np.median(g, axis=0)) ** 2).sum(axis=1))
    k = np.ones(15) / 15          # 150 ms: one blob per shrug
    env = robust_z(np.convolve(jerk, k, "same")) + robust_z(np.convolve(gmag, k, "same"))
    tg = np.arange(t[0], t[-1], 1 / GRID)
    return tg, np.interp(tg, t, env)


def find_triplet(tg, env, win):
    """Find the 3-shrug pattern inside win=(t0, t1): three pulses 0.6-1.6 s
    apart that each fall back towards baseline in between (an MVC plateau
    does not). Returns (gesture time = mean pulse onset, score) or (None, 0)."""
    m = (tg >= win[0]) & (tg <= win[1])
    t, e = tg[m], env[m]
    if len(e) < 3 * GRID:
        return None, 0.0
    base = np.median(e)
    e = e - base
    noise = np.median(np.abs(e)) * 1.4826 + 1e-12
    pk, _ = find_peaks(e, height=4 * noise, distance=int(0.5 * GRID))
    best, best_score = None, 0.0
    for i in range(len(pk) - 2):
        p = pk[i:i + 3]
        gaps = np.diff(t[p])
        if not np.all((gaps > 0.6) & (gaps < 1.6)):
            continue
        h = e[p]
        if h.min() < 0.3 * h.max():
            continue
        if any(e[p[j]:p[j + 1]].min() > 0.3 * min(h[j], h[j + 1]) for j in range(2)):
            continue   # did not relax between pulses -> not a shrug pattern
        # prefer equal heights and even spacing (a posture change next to the
        # gesture gives one big odd pulse)
        regular = max(0.0, 1 - abs(gaps[0] - gaps[1]) / gaps.mean())
        score = h.min() / noise * (h.min() / h.max()) * regular
        if score > best_score:
            onsets = []
            for j in p:
                k = j
                while k > 0 and e[k] > 0.3 * e[j]:
                    k -= 1
                onsets.append(t[k])
            best, best_score = float(np.mean(onsets)), float(score)
    return best, best_score


def match(te, ee, ti, ei, emg_win, imu_win):
    """offset = EMG time - IMU time of the same sync gesture."""
    t_e, s_e = find_triplet(te, ee, emg_win)
    t_i, s_i = find_triplet(ti, ei, imu_win)
    if t_e is None or t_i is None:
        return None, 0.0, t_e
    return t_e - t_i, min(s_e, s_i), t_e


def process(tag):
    emg_path, imu_path = find_raw_pair(tag)
    E = load_opensignals(emg_path)
    I = load_imu(imu_path)
    ev = load_events(imu_path)
    te, ee = emg_envelope(E["t"], E["emg"], E["fs"])
    ti, ei = imu_envelope(I["t"], I["df"])

    syncs = ev.pc_time[ev.label == "sync"].to_numpy() if len(ev) else []
    # start window (narrow around the 'y' marker if you pressed it)
    if len(syncs) >= 1 and syncs[0] < ti[0] + 0.5 * (ti[-1] - ti[0]):
        iw_s = (max(ti[0], syncs[0] - 2), min(ti[-1], syncs[0] + 15))
    else:
        iw_s = (ti[0], min(ti[-1], ti[0] + WIN_IMU_S))
    if len(syncs) >= 1 and syncs[-1] > ti[0] + 0.5 * (ti[-1] - ti[0]):
        iw_e = (max(ti[0], syncs[-1] - 2), min(ti[-1], syncs[-1] + 15))
    else:
        iw_e = (max(ti[0], ti[-1] - WIN_IMU_S), ti[-1])
    ew_s = (te[0], min(te[-1], te[0] + WIN_EMG_S))
    ew_e = (max(te[0], te[-1] - WIN_EMG_S), te[-1])

    off_s, conf_s, tg_s = match(te, ee, ti, ei, ew_s, iw_s)
    off_e, conf_e, tg_e = match(te, ee, ti, ei, ew_e, iw_e)
    if off_s is None and off_e is None:
        raise SystemExit(f"{tag}: sync gesture not found at start or end. "
                         "Check the quick-look of the raw files; redo the session if needed.")
    if off_s is None or off_e is None:
        offset = off_s if off_s is not None else off_e
        diff_ms, agree = float("nan"), False
        print(f"{tag}: only the {'start' if off_s is not None else 'end'} gesture found "
              f"-> offset {offset:.3f} s, LOWER CONFIDENCE")
    else:
        diff_ms = (off_e - off_s) * 1000
        agree = abs(diff_ms) <= AGREE_MS
        offset = (off_s + off_e) / 2 if agree else off_s
        print(f"{tag}: offset start {off_s:.3f} s, end {off_e:.3f} s, diff {diff_ms:+.1f} ms "
              f"-> {'OK' if agree else 'CHECK: gestures disagree, using start'}")

    os.makedirs(PROC_DIR, exist_ok=True)
    emg_df = pd.DataFrame(E["emg"], columns=[f"emg{i + 1}" for i in range(E["emg"].shape[1])])
    emg_df.insert(0, "time_s", np.round(E["t"], 4))
    emg_df.to_csv(os.path.join(PROC_DIR, f"{tag}_emg.csv"), index=False)

    imu_df = I["df"][["ax", "ay", "az", "gx", "gy", "gz"]].copy()
    imu_df.insert(0, "time_s", np.round(I["t"] + offset, 4))
    imu_df.to_csv(os.path.join(PROC_DIR, f"{tag}_imu.csv"), index=False)

    if len(ev):
        ev2 = pd.DataFrame({"time_s": np.round(ev.pc_time + offset, 3), "label": ev.label})
        ev2.to_csv(os.path.join(PROC_DIR, f"{tag}_events.csv"), index=False)

    rep = {
        "tag": tag, "emg_file": os.path.basename(emg_path), "imu_file": os.path.basename(imu_path),
        "offset_s": offset, "offset_start_s": off_s, "offset_end_s": off_e,
        "offset_diff_ms": diff_ms, "sync_ok": bool(agree),
        "conf_start": conf_s, "conf_end": conf_e,
        "sync_start_t": tg_s if tg_s is not None else te[0] + 5, "sync_end_t": tg_e,
        "emg_fs": E["fs"], "emg_channels": E["names"],
        "emg_lost": E["lost"], "emg_loss_pct": 100 * E["lost"] / E["expected"],
        "imu_lost": I["lost"], "imu_loss_pct": 100 * I["lost"] / max(I["expected"], 1),
        "imu_rate_hz": len(I["t"]) / (I["t"][-1] - I["t"][0]),
        "imu_jitter_ms": I["jitter_ms"], "imu_arrival_p99_ms": I["arrival_p99_ms"],
        "n_events": int(len(ev)),
    }
    with open(os.path.join(PROC_DIR, f"{tag}_sync.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(f"  loss EMG {rep['emg_loss_pct']:.3f} %, IMU {rep['imu_loss_pct']:.3f} %, "
          f"IMU rate {rep['imu_rate_hz']:.1f} Hz, jitter {rep['imu_jitter_ms']:.1f} ms")
    return rep


if __name__ == "__main__":
    ensure_dirs()
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "--all":
        tags = [os.path.basename(p)[4:-4] for p in sorted(glob.glob(os.path.join(RAW_DIR, "emg_*.txt")))]
        tags = [t for t in tags if not t.startswith("LINK")]
    else:
        tags = sys.argv[1:]
    for t in tags:
        process(t)
