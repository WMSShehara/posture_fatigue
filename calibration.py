"""Compute each person's MVC and neutral posture from the calibration file.

Usage:
    python calibration.py P01        # needs data/processed/P01_CAL_*
    python calibration.py --all

Uses your markers: 'n' (neutral posture block) and 'm' (each MVC trial).
Writes data/processed/P01_calib.json:
    mvc_rms_mv   per EMG channel: highest 1 s RMS over the MVC trials
    rest_rms_mv  per EMG channel: RMS during the neutral block
    neutral_deg  mean flexion angle while sitting upright (becomes 0 deg)
    gyro_bias    mean gyro reading while still
If CAL_END exists, also reports how much the MVC dropped by the end of the day.
"""
import glob
import json
import os
import sys

import numpy as np

from common import (GYRO_FLEX, PROC_DIR, blocks_from_events, emg_filter,
                    flexion_angle, gyro_sign_from, load_processed, moving_rms)


def mvc_from(emg, ev, fs, label="mvc"):
    t = emg.time_s.to_numpy()
    chans = [c for c in emg.columns if c.startswith("emg")]
    x = emg_filter(emg[chans].to_numpy(), fs)
    blocks = [b for b in blocks_from_events(ev) if b[0] == label] if len(ev) else []
    if not blocks:
        print("  ! no 'm' markers: using the strongest 1 s of the whole file as MVC")
        blocks = [("mvc", t[0], t[-1])]
    mvc = []
    for c in range(len(chans)):
        r = moving_rms(x[:, c], fs, 1.0)
        best = max(r[(t >= s) & (t < min(e, s + 8))].max() for _, s, e in blocks)
        mvc.append(float(best))
    return mvc, x, t, chans


def calibrate(person):
    tag = f"{person}_CAL"
    emg, imu, ev, sync = load_processed(tag)
    fs = sync["emg_fs"]
    mvc, x, t, chans = mvc_from(emg, ev, fs)

    neu = [b for b in blocks_from_events(ev) if b[0] == "neutral"] if len(ev) else []
    ti = imu.time_s.to_numpy()
    if neu:
        _, s, e = neu[0]
        e = min(e, s + 30)
    else:
        print("  ! no 'n' marker: using 10 s after the start sync as neutral")
        s, e = sync["sync_start_t"] + 6, sync["sync_start_t"] + 16
    mi = (ti >= s) & (ti < e)
    me = (t >= s) & (t < e)
    gyro_bias = float(imu[GYRO_FLEX][mi].mean())
    gsign = gyro_sign_from(imu)
    ang = flexion_angle(imu, ti, gyro_bias, gsign)
    neutral = float(ang[mi].mean())
    rest = [float(np.sqrt(np.mean(x[me, c] ** 2))) for c in range(len(chans))]

    out = {"person": person, "channels": chans, "mvc_rms_mv": mvc, "rest_rms_mv": rest,
           "mvc_to_rest": [m / r if r > 0 else np.inf for m, r in zip(mvc, rest)],
           "neutral_deg": neutral, "gyro_bias": gyro_bias, "gyro_sign": gsign}

    end_tag = f"{person}_CAL_END"
    if os.path.exists(os.path.join(PROC_DIR, f"{end_tag}_emg.csv")):
        e2, _, ev2, s2 = load_processed(end_tag)
        mvc_end, *_ = mvc_from(e2, ev2, s2["emg_fs"])
        out["mvc_end_rms_mv"] = mvc_end
        out["mvc_drop_pct"] = [100 * (1 - b / a) for a, b in zip(mvc, mvc_end)]

    with open(os.path.join(PROC_DIR, f"{person}_calib.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"{person}: MVC {[round(m, 3) for m in mvc]} mV, rest {[round(r, 4) for r in rest]} mV, "
          f"MVC/rest {[round(v, 1) for v in out['mvc_to_rest']]}, neutral {neutral:.1f} deg")
    for c, v in enumerate(out["mvc_to_rest"]):
        if v < 10:
            print(f"  ! {chans[c]}: MVC is only {v:.1f}x rest. Check electrodes (target >= 10x).")
    if "mvc_drop_pct" in out:
        print(f"  end-of-day MVC drop: {[round(d, 1) for d in out['mvc_drop_pct']]} %")
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "--all":
        people = sorted({os.path.basename(p).split("_")[0]
                         for p in glob.glob(os.path.join(PROC_DIR, "*_CAL_emg.csv"))})
    else:
        people = sys.argv[1:]
    for p in people:
        calibrate(p)
