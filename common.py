"""Shared settings and helpers for the posture + trapezius fatigue pipeline.

Every other script imports this file. Change the SETTINGS block if your
hardware or sensor orientation differs.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, lfilter, welch

# ---------------------------------------------------------------- SETTINGS
RAW_DIR = "data/raw"
PROC_DIR = "data/processed"
FEAT_DIR = "data/features"
RESULTS_DIR = "data/results"

# EMG (biosignalsplux EMG sensor)
EMG_VCC = 3.0          # V
EMG_GAIN = 1000        # biosignalsplux EMG sensor gain
EMG_BAND = (20, 450)   # Hz
MAINS_HZ = 50          # Finland / Europe

# IMU orientation: MPU6050 flat on the spine (C7-T2), x axis pointing UP.
# Upright posture -> ax ~ +1 g, az ~ 0. Flexion tilts gravity into z.
AXIS_UP = "ax"
AXIS_PERP = "az"       # axis perpendicular to the back
GYRO_FLEX = "gy"       # gyro axis that turns when you bend forward
FLEX_SIGN = +1         # set to -1 if bending forward gives NEGATIVE angles in the pilot
COMP_ALPHA = 0.98      # complementary filter weight on the gyro
IMU_FS = 100           # Hz, set in the ESP32 sketch

# Analysis
WIN_S = 30             # typing window length (s)
GAP_PMVC = 0.5         # EMG gap = below 0.5 %MVC ...
GAP_MIN_S = 0.2        # ... for at least 0.2 s
FLEX_THRESHOLDS = (15, 20)  # degrees
BLOCK_TRIM_S = 2       # cut from both ends of each block (key-press timing, transitions)

# Event keys typed into imu_logger.py (letter + Enter)
EVENT_KEYS = {
    "y": "sync", "r": "rest", "a": "armhold", "t": "typing",
    "u": "upright", "s": "slouched", "n": "neutral", "m": "mvc",
    "x": "end",
}
# -------------------------------------------------------------------------


def ensure_dirs():
    for d in (RAW_DIR, PROC_DIR, FEAT_DIR, RESULTS_DIR):
        os.makedirs(d, exist_ok=True)


def split_tag(tag):
    """'P01_S2' -> ('P01', 'S2')."""
    parts = tag.split("_")
    return parts[0], "_".join(parts[1:])


# ------------------------------------------------------------- raw loaders
def load_opensignals(path):
    """Read an OpenSignals .txt export.

    Uses the JSON header for column names, sampling rate and resolution.
    Time is rebuilt from the nSeq counter (0..15), so lost samples leave a
    gap in time instead of shifting everything after them.
    """
    header, n_hdr = None, 0
    with open(path, encoding="latin-1") as f:
        for line in f:
            if not line.startswith("#"):
                break
            n_hdr += 1
            s = line[1:].strip()
            if s.startswith("{"):
                try:
                    header = json.loads(s)
                except json.JSONDecodeError:
                    pass
    df = pd.read_csv(path, sep="\t", header=None, skiprows=n_hdr)
    df = df.dropna(axis=1, how="all")

    dev = next(iter(header.values())) if isinstance(header, dict) and header else {}
    cols = dev.get("column")
    if cols and len(cols) == df.shape[1]:
        df.columns = cols
    else:
        df.columns = ["nSeq", "DI"] + [f"CH{i}" for i in range(1, df.shape[1] - 1)]
        print(f"  ! {os.path.basename(path)}: no usable header, assuming nSeq, DI, CH1...")
    fs = float(dev.get("sampling rate", 1000))
    res = dev.get("resolution", [16])
    bits = int(res[-1] if isinstance(res, list) else res)

    emg_names = [c for c in df.columns if str(c).upper().startswith(("CH", "A"))
                 and c not in ("nSeq", "DI")]
    adc = df[emg_names].to_numpy(dtype=float)
    emg_mv = (adc / 2 ** bits - 0.5) * EMG_VCC / EMG_GAIN * 1000.0

    nseq = df["nSeq"].to_numpy(dtype=int)
    step = np.diff(nseq) % 16
    step[step == 0] = 16
    idx = np.concatenate([[0], np.cumsum(step)])
    lost = int((step - 1).sum())
    return {
        "t": idx / fs, "emg": emg_mv, "fs": fs, "names": emg_names,
        "lost": lost, "expected": int(idx[-1] + 1),
    }


def load_imu(path):
    """Read an imu_logger.py CSV. Time comes from the ESP32 clock (millis),
    mapped onto the PC clock with a straight-line fit. This removes the
    USB/OS buffering jitter of the PC arrival times."""
    df = pd.read_csv(path)
    ms = df["millis"].to_numpy(dtype=float) / 1000.0
    pc = df["pc_time"].to_numpy(dtype=float)
    b, a = np.polyfit(ms, pc, 1)
    t = a + b * ms
    seq = df["seq"].to_numpy(dtype=int)
    d = np.diff(seq)
    lost = int(d[d > 1].sum() - (d > 1).sum())
    arrival = np.diff(pc)
    return {
        "t": t, "df": df, "lost": lost, "expected": int(seq[-1] - seq[0] + 1),
        "jitter_ms": float(np.std(pc - t) * 1000),
        "arrival_p99_ms": float(np.percentile(arrival, 99) * 1000) if len(arrival) else np.nan,
    }


def load_events(imu_path):
    p = imu_path.replace(".csv", "_events.csv")
    if os.path.exists(p):
        return pd.read_csv(p)
    return pd.DataFrame(columns=["pc_time", "label"])


def find_raw_pair(tag):
    emg = os.path.join(RAW_DIR, f"emg_{tag}.txt")
    imus = [p for p in glob.glob(os.path.join(RAW_DIR, f"imu_{tag}_*.csv"))
            if not p.endswith("_events.csv")]
    if not os.path.exists(emg):
        raise SystemExit(f"Missing {emg} (rename the OpenSignals file).")
    if not imus:
        raise SystemExit(f"Missing {RAW_DIR}/imu_{tag}_*.csv")
    return emg, sorted(imus)[-1]


# ------------------------------------------------------------------ signal
def emg_filter(x, fs):
    hi = min(EMG_BAND[1], 0.45 * fs)
    b, a = butter(4, [EMG_BAND[0] / (fs / 2), hi / (fs / 2)], btype="band")
    y = filtfilt(b, a, x, axis=0)
    if MAINS_HZ < fs / 2 - 1:
        bn, an = iirnotch(MAINS_HZ / (fs / 2), Q=30)
        y = filtfilt(bn, an, y, axis=0)
    return y


def moving_rms(x, fs, win_s):
    n = max(1, int(round(win_s * fs)))
    k = np.ones(n) / n
    return np.sqrt(np.convolve(x ** 2, k, mode="same"))


def mdf_mnf(x, fs):
    """Median and mean frequency of a band-passed (NOT rectified) EMG."""
    nper = min(len(x), int(0.5 * fs))
    f, p = welch(x, fs, nperseg=nper, noverlap=nper // 2)
    band = (f >= EMG_BAND[0]) & (f <= min(EMG_BAND[1], fs / 2))
    f, p = f[band], p[band]
    if p.sum() <= 0:
        return np.nan, np.nan
    c = np.cumsum(p) / p.sum()
    return float(f[np.searchsorted(c, 0.5)]), float((f * p).sum() / p.sum())


def acc_angle(df):
    return FLEX_SIGN * np.degrees(np.arctan2(df[AXIS_PERP].to_numpy(),
                                             df[AXIS_UP].to_numpy()))


def flexion_angle(df, t, gyro_bias=0.0, gyro_sign=None):
    """Complementary filter: upper-back flexion in degrees (not yet zeroed)."""
    th_acc = acc_angle(df)
    g = df[GYRO_FLEX].to_numpy() - gyro_bias
    if gyro_sign is None:
        gyro_sign = gyro_sign_from(df)
    dt = np.median(np.diff(t))
    u = COMP_ALPHA * gyro_sign * g * dt + (1 - COMP_ALPHA) * th_acc
    th, _ = lfilter([1.0], [1.0, -COMP_ALPHA], u, zi=[COMP_ALPHA * th_acc[0]])
    return th


def gyro_sign_from(df):
    """Pick the gyro sign that agrees with the accelerometer angle change."""
    th = acc_angle(df)
    g = df[GYRO_FLEX].to_numpy()
    c = np.corrcoef(np.diff(th), g[1:])[0, 1]
    return 1.0 if not np.isfinite(c) or c >= 0 else -1.0


def blocks_from_events(ev, trim=0.0):
    """Events (time_s, label) -> list of (label, start, end). Each event starts
    a block that ends at the next event. 'sync' and 'end' only close blocks.
    trim seconds are removed from both ends of every block."""
    ev = ev.sort_values("time_s").reset_index(drop=True)
    out = []
    for i, r in ev.iterrows():
        if r.label in ("sync", "end"):
            continue
        end = ev.time_s.iloc[i + 1] if i + 1 < len(ev) else np.inf
        out.append((r.label, float(r.time_s) + trim, float(end) - trim))
    return out


def load_processed(tag):
    emg = pd.read_csv(os.path.join(PROC_DIR, f"{tag}_emg.csv"))
    imu = pd.read_csv(os.path.join(PROC_DIR, f"{tag}_imu.csv"))
    evp = os.path.join(PROC_DIR, f"{tag}_events.csv")
    ev = pd.read_csv(evp) if os.path.exists(evp) else pd.DataFrame(columns=["time_s", "label"])
    with open(os.path.join(PROC_DIR, f"{tag}_sync.json")) as f:
        sync = json.load(f)
    return emg, imu, ev, sync
