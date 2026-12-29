"""Train and validate the two small models (leave-one-person-out).

Usage:
    python train_model.py

M1 posture : upright vs slouched windows from the S1 posture block.
             Compared: angle threshold only / IMU features / IMU + EMG.
M2 fatigue : typing windows, S1 vs S3 (binary) and S1/S2/S3 (3 classes).
             Features are standardised within each person (no labels used),
             so the model cannot just recognise who the person is.
Prints accuracy per left-out person, confusion matrices, feature importance,
and the angle threshold to paste into the ESP32 sketch.
"""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import FEAT_DIR, RESULTS_DIR

files = sorted(glob.glob(os.path.join(FEAT_DIR, "feat_*.csv")))
if not files:
    raise SystemExit("No data/features/feat_*.csv. Run features.py --all first.")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

IMU_F = ["flex_mean_deg", "flex_std_deg", "pct_over_15deg", "pct_over_20deg"]
EMG_F = [c for c in df.columns if c.startswith("emg") and
         c.endswith(("_rms_pmvc", "_p90", "_gaps_per_min", "_mdf_hz"))]


def models():
    return {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=3, random_state=0),
    }


def best_threshold(x, y):
    """Angle threshold that best separates slouched (1) from upright (0)."""
    cands = np.arange(0, 45.5, 0.5)     # candidate thresholds (deg)
    accs = np.array([((x > c).astype(int) == y).mean() for c in cands])
    best = cands[accs == accs.max()]
    return float((best.min() + best.max()) / 2)   # middle of the best range


def lopo(X, y, groups, model, labels):
    pred = np.empty_like(y)
    per = {}
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        m = model.fit(X.iloc[tr], y[tr])
        pred[te] = m.predict(X.iloc[te])
        per[groups[te][0]] = (pred[te] == y[te]).mean()
    acc = (pred == y).mean()
    return acc, per, confusion_matrix(y, pred, labels=labels)


def report(name, acc, per, cm, labels, names):
    fold = ", ".join(f"{k} {v:.2f}" for k, v in per.items())
    print(f"  {name:22s} accuracy {acc:.2f}  (per left-out person: {fold})")
    if cm is not None:
        print("    confusion (rows = true, cols = predicted):", names)
        for n, r in zip(names, cm):
            print(f"      {n:9s} {r}")


lines = []
# ---------------------------------------------------------------- M1
m1 = df[df.block.isin(["upright", "slouched"])].reset_index(drop=True)
print("\n=== M1 posture: upright (0) vs slouched (1) ===")
if m1.person.nunique() < 2:
    print("  needs at least 2 people for leave-one-person-out.")
else:
    y = (m1.block == "slouched").astype(int).to_numpy()
    g = m1.person.to_numpy()
    print(f"  {len(m1)} windows, {m1.person.nunique()} people, chance 0.50")
    # threshold baseline, chosen on training people only
    pred = np.empty_like(y)
    for tr, te in LeaveOneGroupOut().split(m1, y, g):
        th = best_threshold(m1.flex_mean_deg.to_numpy()[tr], y[tr])
        pred[te] = (m1.flex_mean_deg.to_numpy()[te] > th).astype(int)
    per = {gg: (pred[g == gg] == y[g == gg]).mean() for gg in np.unique(g)}
    report("Angle threshold", (pred == y).mean(), per, None, None, None)
    for fset_name, fset in [("IMU only", IMU_F), ("IMU + EMG", IMU_F + EMG_F)]:
        for mname, mdl in models().items():
            acc, per, cm = lopo(m1[fset], y, g, mdl, [0, 1])
            report(f"{mname}, {fset_name}", acc, per, cm, [0, 1], ["upright", "slouched"])
    th_all = best_threshold(m1.flex_mean_deg.to_numpy(), y)
    lines.append(f"#define FLEX_WARN_DEG {th_all:.0f}   // from train_model.py, all people")
    print(f"\n  Threshold on all data: {th_all:.1f} deg")

# ---------------------------------------------------------------- M2
typ = df[df.block == "typing"].reset_index(drop=True)
feats = IMU_F + EMG_F
z = typ.copy()
z[feats] = typ.groupby("person")[feats].transform(lambda v: (v - v.mean()) / (v.std() + 1e-9))

for title, sessions in [("S1 (fresh) vs S3 (fatigued), chance 0.50", ["S1", "S3"]),
                        ("S1 / S2 / S3, chance 0.33", ["S1", "S2", "S3"])]:
    print(f"\n=== M2 fatigue: {title} ===")
    d = z[z.session.isin(sessions)].reset_index(drop=True)
    if d.person.nunique() < 2 or d.session.nunique() < len(sessions):
        print("  not enough people or sessions yet.")
        continue
    y = d.session.map({s: i for i, s in enumerate(sessions)}).to_numpy()
    g = d.person.to_numpy()
    print(f"  {len(d)} windows, {d.person.nunique()} people")
    for mname, mdl in models().items():
        acc, per, cm = lopo(d[feats], y, g, mdl, list(range(len(sessions))))
        report(mname, acc, per, cm, None, sessions)
    rf = RandomForestClassifier(n_estimators=300, max_depth=3, random_state=0).fit(d[feats], y)
    imp = sorted(zip(feats, rf.feature_importances_), key=lambda t: -t[1])[:6]
    print("  top features:", ", ".join(f"{f} {v:.2f}" for f, v in imp))

if lines:
    with open(os.path.join(RESULTS_DIR, "esp32_thresholds.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\nPaste into esp32_imu.ino:\n  " + "\n  ".join(lines))
