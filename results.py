"""Tables and plots for the hypotheses (run after features.py --all).

Usage:
    python results.py

H1 fatigue:  arm-hold RMS and MDF per person and session (S1 -> S2 -> S3)
H2 posture:  upright vs slouched in S1; flexion vs %MVC over all typing windows
Also: Borg ratings can be added by hand to data/results/borg.csv
      (columns person,session,borg) and are then plotted with the rest.
Writes CSV tables and PNG figures to data/results/.
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

from common import FEAT_DIR, RESULTS_DIR

os.makedirs(RESULTS_DIR, exist_ok=True)


def load(pattern):
    files = sorted(glob.glob(os.path.join(FEAT_DIR, pattern)))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


arm = load("armhold_*.csv")
feat = load("feat_*.csv")

# ---------------- H1
if len(arm):
    h1 = arm.pivot_table(index=["person", "channel"], columns="session",
                         values=["rms_mean_pmvc", "mdf_mean_hz", "mdf_slope_hz_per_s"]).round(3)
    h1.to_csv(os.path.join(RESULTS_DIR, "H1_armhold_by_session.csv"))
    print("H1  arm-hold test per session\n", h1, "\n")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for (p, ch), d in arm.groupby(["person", "channel"]):
        d = d.sort_values("session")
        ax[0].plot(d.session, d.rms_mean_pmvc, "o-", label=f"{p} {ch}")
        ax[1].plot(d.session, d.mdf_mean_hz, "o-", label=f"{p} {ch}")
    ax[0].set_ylabel("Arm-hold RMS (%MVC)")
    ax[1].set_ylabel("Arm-hold median frequency (Hz)")
    ax[0].set_title("Expected: rises with fatigue")
    ax[1].set_title("Expected: falls with fatigue")
    ax[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "H1_armhold.png"), dpi=130)
    plt.close(fig)

# ---------------- H2
if len(feat):
    ch_rms = [c for c in feat.columns if c.endswith("_rms_pmvc")]
    ch_gap = [c for c in feat.columns if c.endswith("_gaps_per_min")]
    feat["rms_pmvc_mean"] = feat[ch_rms].mean(axis=1)
    feat["gaps_per_min_mean"] = feat[ch_gap].mean(axis=1)

    post = feat[feat.block.isin(["upright", "slouched"])]
    if len(post):
        h2a = post.groupby(["person", "block"])[["flex_mean_deg", "rms_pmvc_mean", "gaps_per_min_mean"]].mean().round(2)
        h2a.to_csv(os.path.join(RESULTS_DIR, "H2_upright_vs_slouched.csv"))
        print("H2a upright vs slouched (S1)\n", h2a, "\n")

    typ = feat[feat.block == "typing"]
    if len(typ) > 3:
        rho, p = spearmanr(typ.flex_mean_deg, typ.rms_pmvc_mean)
        print(f"H2b typing windows: Spearman rho(flexion, %MVC) = {rho:.2f}, p = {p:.3g}, n = {len(typ)}\n")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for (p_, s), d in typ.groupby(["person", "session"]):
            ax.scatter(d.flex_mean_deg, d.rms_pmvc_mean, s=18, label=f"{p_} {s}")
        ax.set_xlabel("Mean flexion in window (deg)")
        ax.set_ylabel("Trapezius RMS (%MVC, both sides)")
        ax.set_title(f"Spearman rho = {rho:.2f} (n = {len(typ)})")
        ax.legend(fontsize=7, ncol=3)
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "H2_flexion_vs_emg.png"), dpi=130)
        plt.close(fig)

    summ = typ.groupby(["person", "session"])[["flex_mean_deg", "pct_over_20deg",
                                               "rms_pmvc_mean", "gaps_per_min_mean"]].mean().round(2)
    borg_p = os.path.join(RESULTS_DIR, "borg.csv")
    if os.path.exists(borg_p):
        summ = summ.join(pd.read_csv(borg_p).set_index(["person", "session"]))
    summ.to_csv(os.path.join(RESULTS_DIR, "typing_summary_by_session.csv"))
    print("Typing task per session\n", summ)

print(f"\nTables and figures saved in {RESULTS_DIR}/")
