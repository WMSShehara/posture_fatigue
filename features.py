"""Extract features from one session and run the quality checks.

Usage:
    python features.py P01_S1
    python features.py --all          # every processed S1/S2/S3 recording

Needs data/processed/<TAG>_* (merge_sync.py) and <PERSON>_calib.json.
Writes:
    data/features/feat_<TAG>.csv      one row per 30 s window of typing,
                                      upright or slouched blocks
    data/features/armhold_<TAG>.csv   fatigue indices of the 60 s arm-hold
    data/features/quality.csv         PASS/FAIL checks (one row per session)
    data/features/quicklook_<TAG>.png EMG and angle with the blocks shaded
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (BLOCK_TRIM_S, FEAT_DIR, FLEX_THRESHOLDS, GAP_MIN_S, GAP_PMVC, PROC_DIR,
                    WIN_S, blocks_from_events, emg_filter, flexion_angle,
                    load_processed, mdf_mnf, moving_rms, split_tag)

# Fallback block timing (s after the start sync) if no markers were typed
DEFAULT_TIMING = [("rest", 6, 66), ("armhold", 66, 126), ("rest", 126, 156),
                  ("typing", 156, 456)]
DEFAULT_S1_EXTRA = [("rest", 456, 486), ("upright", 486, 606), ("rest", 606, 636),
                    ("slouched", 636, 756)]


def longest_run(mask, fs):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best / fs


def gaps_per_min(env_pmvc, fs):
    below = env_pmvc < GAP_PMVC
    edges = np.diff(np.concatenate([[0], below.astype(int), [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    n = int(((ends - starts) / fs >= GAP_MIN_S).sum())
    return n / (len(env_pmvc) / fs / 60)


def session_blocks(tag, ev, sync):
    if len(ev) and (ev.label != "sync").any():
        return blocks_from_events(ev, BLOCK_TRIM_S), "markers"
    _, ses = split_tag(tag)
    t0 = sync["sync_start_t"]
    plan = DEFAULT_TIMING + (DEFAULT_S1_EXTRA if ses == "S1" else [])
    print("  ! no markers: using default protocol timing after the start sync")
    trim = 2 * BLOCK_TRIM_S   # timing is less exact without markers
    return [(lab, t0 + a + trim, t0 + b - trim) for lab, a, b in plan], "default timing"


def process(tag):
    person, ses = split_tag(tag)
    emg, imu, ev, sync = load_processed(tag)
    with open(os.path.join(PROC_DIR, f"{person}_calib.json")) as f:
        cal = json.load(f)
    fs = sync["emg_fs"]
    te = emg.time_s.to_numpy()
    chans = [c for c in emg.columns if c.startswith("emg")]
    x = emg_filter(emg[chans].to_numpy(), fs)
    env = np.column_stack([moving_rms(x[:, c], fs, 0.2) / cal["mvc_rms_mv"][c] * 100
                           for c in range(len(chans))])

    ti = imu.time_s.to_numpy()
    fsi = 1 / np.median(np.diff(ti))
    flex = flexion_angle(imu, ti, cal["gyro_bias"], cal["gyro_sign"]) - cal["neutral_deg"]

    blocks, block_src = session_blocks(tag, ev, sync)
    rows, arm_rows = [], []
    for lab, s, e in blocks:
        e = min(e, te[-1], ti[-1])
        if lab in ("typing", "upright", "slouched"):
            n_win = int((e - s) // WIN_S)
            for w in range(n_win):
                ws, we = s + w * WIN_S, s + (w + 1) * WIN_S
                me, mi = (te >= ws) & (te < we), (ti >= ws) & (ti < we)
                row = {"person": person, "session": ses, "block": lab, "window": w,
                       "t_start_s": round(ws, 2)}
                for c, ch in enumerate(chans):
                    seg, en = x[me, c], env[me, c]
                    row[f"{ch}_rms_pmvc"] = float(np.sqrt(np.mean(seg ** 2)) / cal["mvc_rms_mv"][c] * 100)
                    row[f"{ch}_p10"], row[f"{ch}_p50"], row[f"{ch}_p90"] = np.percentile(en, [10, 50, 90])
                    row[f"{ch}_gaps_per_min"] = gaps_per_min(en, fs)
                    row[f"{ch}_mdf_hz"], row[f"{ch}_mnf_hz"] = mdf_mnf(seg, fs)
                fl = flex[mi]
                row["flex_mean_deg"] = float(fl.mean())
                row["flex_std_deg"] = float(fl.std())
                for th in FLEX_THRESHOLDS:
                    row[f"pct_over_{th}deg"] = float((fl > th).mean() * 100)
                row[f"longest_over_{FLEX_THRESHOLDS[-1]}deg_s"] = longest_run(fl > FLEX_THRESHOLDS[-1], fsi)
                rows.append(row)
        elif lab == "armhold":
            me = (te >= s) & (te < e)
            for c, ch in enumerate(chans):
                tt, seg = te[me], x[me, c]
                t1 = np.arange(tt[0], tt[-1] - 1, 1.0)
                rms1 = [np.sqrt(np.mean(seg[(tt >= a) & (tt < a + 1)] ** 2)) / cal["mvc_rms_mv"][c] * 100 for a in t1]
                t5 = np.arange(tt[0], tt[-1] - 5, 5.0)
                mdf5 = [mdf_mnf(seg[(tt >= a) & (tt < a + 5)], fs)[0] for a in t5]
                arm_rows.append({
                    "person": person, "session": ses, "channel": ch,
                    "duration_s": round(tt[-1] - tt[0], 1),
                    "rms_mean_pmvc": float(np.mean(rms1)),
                    "rms_slope_pmvc_per_s": float(np.polyfit(t1 - t1[0], rms1, 1)[0]),
                    "mdf_mean_hz": float(np.mean(mdf5)),
                    "mdf_slope_hz_per_s": float(np.polyfit(t5 - t5[0], mdf5, 1)[0]),
                })

    os.makedirs(FEAT_DIR, exist_ok=True)
    feat = pd.DataFrame(rows)
    feat.to_csv(os.path.join(FEAT_DIR, f"feat_{tag}.csv"), index=False)
    if arm_rows:
        pd.DataFrame(arm_rows).to_csv(os.path.join(FEAT_DIR, f"armhold_{tag}.csv"), index=False)

    # ---- quality checks
    rest = [b for b in blocks if b[0] == "rest"]
    q = {"tag": tag, "blocks_from": block_src, "sync_ok": sync["sync_ok"],
         "offset_diff_ms": round(sync["offset_diff_ms"], 1),
         "emg_loss_pct": round(sync["emg_loss_pct"], 3), "imu_loss_pct": round(sync["imu_loss_pct"], 3),
         "loss_ok": sync["emg_loss_pct"] < 1 and sync["imu_loss_pct"] < 1}
    if rest:
        _, s, e = rest[0]
        me, mi = (te >= s) & (te < e), (ti >= s) & (ti < e)
        rr = [float(np.sqrt(np.mean(x[me, c] ** 2)) / cal["mvc_rms_mv"][c] * 100) for c in range(len(chans))]
        q["rest_pmvc"] = [round(v, 2) for v in rr]
        q["rest_ok"] = all(v < 2 for v in rr)
        q["rest_flex_deg"] = round(float(flex[mi].mean()), 1)
        q["imu_ok"] = abs(q["rest_flex_deg"]) <= 5
    q["mvc_ok"] = all(v >= 10 for v in cal["mvc_to_rest"])
    q["PASS"] = all(q.get(k, True) for k in ("sync_ok", "loss_ok", "rest_ok", "imu_ok", "mvc_ok"))
    qp = os.path.join(FEAT_DIR, "quality.csv")
    qdf = pd.read_csv(qp) if os.path.exists(qp) else pd.DataFrame()
    if len(qdf):
        qdf = qdf[qdf.tag != tag]
    pd.concat([qdf, pd.DataFrame([{k: str(v) if isinstance(v, list) else v for k, v in q.items()}])]
              ).to_csv(qp, index=False)
    fails = [k for k in ("sync_ok", "loss_ok", "rest_ok", "imu_ok", "mvc_ok") if q.get(k) is False]
    print(f"{tag}: {len(feat)} windows, {len(arm_rows)} arm-hold rows, "
          f"quality {'PASS' if q['PASS'] else 'FAIL: ' + ', '.join(fails)}")

    # ---- quick-look plot
    fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    step = max(1, int(fs / 50))
    for c, ch in enumerate(chans):
        ax[0].plot(te[::step], env[::step, c], lw=0.6, label=ch)
    ax[0].set_ylabel("EMG envelope (%MVC)")
    ax[0].legend(loc="upper right")
    ax[1].plot(ti, flex, lw=0.8, color="k")
    ax[1].axhline(FLEX_THRESHOLDS[-1], ls="--", color="grey", lw=0.8)
    ax[1].set_ylabel("Flexion (deg from neutral)")
    ax[1].set_xlabel("Time (s)")
    colors = {"rest": "#ddd", "armhold": "#f8c471", "typing": "#aed6f1",
              "upright": "#a9dfbf", "slouched": "#f5b7b1"}
    for lab, s, e in blocks:
        if np.isfinite(e):
            for a in ax:
                a.axvspan(s, e, color=colors.get(lab, "#eee"), alpha=0.5, lw=0)
            ax[0].text(s, ax[0].get_ylim()[1] * 0.95, lab, fontsize=8, va="top")
    fig.suptitle(tag)
    fig.tight_layout()
    fig.savefig(os.path.join(FEAT_DIR, f"quicklook_{tag}.png"), dpi=110)
    plt.close(fig)
    return feat


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "--all":
        tags = sorted(os.path.basename(p)[:-8] for p in glob.glob(os.path.join(PROC_DIR, "*_S[0-9]_emg.csv")))
    else:
        tags = sys.argv[1:]
    for t in tags:
        process(t)
