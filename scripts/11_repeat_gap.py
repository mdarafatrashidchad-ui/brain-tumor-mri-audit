#!/usr/bin/env python3
"""
11_repeat_gap.py -- leakage gap (P0 accuracy - P1 accuracy) over several independent 5-fold partitions (reviewer R7-1).

Reads the out-of-fold test predictions that 03_train_eval.py wrote:
    <runs>/<P0|P1>/<model>/s<seed>/pred_test.csv
Repeat 0 = the original partition (seed ids 10..14, folder runs_cv); repeat r >= 1 = seed ids 10*(r+1)+k (folder runs_cv_rep).
For every model and repeat the five folds are pooled (every Figshare slice is tested once), then

  * gap_r   = acc(P0) - acc(P1)  for each repeat r            -> partition + seed variance (mean, SD, min, max over repeats)
  * CI_pat  = 95 % percentile interval of the repeat-averaged gap, bootstrap over PATIENTS (test-sampling variance)
  * CI_joint= 95 % interval when patients AND repeats are resampled together (both sources of variance)
  * ALL     = mean over the models (same patient resamples for every model), like the paper's "mean of models" row

    F:\\btumor\\venv\\Scripts\\python.exe 11_repeat_gap.py --runs F:\\btumor\\runs_cv F:\\btumor\\runs_cv_rep ^
        --splits F:\\btumor\\data\\splits.csv --out F:\\btumor\\results_repeats
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

CLASSES = ["glioma", "meningioma", "pituitary"]
FOLDS = 5


def seed_base(r):
    return 10 * (r + 1)


def load_pooled(runs, proto, model, r, off=0):
    parts = []
    for k in range(FOLDS):
        f = None
        for rd in runs:
            c = Path(rd) / proto / model / f"s{off + seed_base(r) + k}" / "pred_test.csv"
            if c.exists():
                f = c
                break
        if f is None:
            return None
        parts.append(pd.read_csv(f))
    d = pd.concat(parts, ignore_index=True)
    if d["uid"].duplicated().any():
        raise SystemExit(f"{proto}/{model}/repeat {r}: a slice appears in more than one test fold")
    return d


def macro_f1(y, p):
    f = []
    for c in CLASSES:
        tp = ((y == c) & (p == c)).sum()
        fp = ((y != c) & (p == c)).sum()
        fn = ((y == c) & (p != c)).sum()
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run folders, searched in this order")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=["arch2", "arch5", "msdse", "mobilenetv3s", "efficientnetb0", "resnet18"])
    ap.add_argument("--max_repeat", type=int, default=9)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--p1_offset", type=int, default=0, help="100 = P1 folds grouped by base patient ID (02d_cv_baseid.py)")
    ap.add_argument("--base_id", action="store_true", help="bootstrap over base patient IDs (trailing letter removed)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    sp = pd.read_csv(a.splits, usecols=["uid", "dataset", "group", "class"], dtype=str, keep_default_na=False)
    sp = sp[sp["dataset"] == "figshare"].sort_values("uid").reset_index(drop=True)
    uids = sp["uid"].values
    ytrue = sp["class"].values
    grp = sp["group"].str.replace(r"(?<=\d)[A-Z]$", "", regex=True) if a.base_id else sp["group"]
    pat, pidx = np.unique(grp.values, return_inverse=True)
    P, N = len(pat), len(sp)
    n_p = np.bincount(pidx, minlength=P).astype(float)
    print(f"{N} slices, {P} patients")

    rng = np.random.default_rng(a.seed)
    W = rng.multinomial(P, np.full(P, 1 / P), size=a.B).astype(float)      # patient resamples, shared by all models
    den = W @ n_p                                                          # (B,)
    R_pick = {}                                                            # repeat resample, per number of repeats

    rows, per_rep, cls_rows = [], [], []
    gaps_by_model = {}                                                     # model -> (B x R) bootstrap gaps, point gaps
    for m in a.models:
        C0, C1, reps, accs = [], [], [], []
        for r in range(a.max_repeat + 1):
            d0, d1 = load_pooled(a.runs, "P0", m, r), load_pooled(a.runs, "P1", m, r, a.p1_offset)
            if d0 is None or d1 is None:
                if r == 0:
                    break
                continue
            d0 = d0.set_index("uid").loc[uids]
            d1 = d1.set_index("uid").loc[uids]
            assert (d0["y_true"].values == ytrue).all() and (d1["y_true"].values == ytrue).all()
            c0 = (d0["y_pred"].values == ytrue).astype(float)
            c1 = (d1["y_pred"].values == ytrue).astype(float)
            C0.append(np.bincount(pidx, weights=c0, minlength=P))
            C1.append(np.bincount(pidx, weights=c1, minlength=P))
            reps.append(r)
            rec = {c: (c0[ytrue == c].mean() - c1[ytrue == c].mean()) for c in CLASSES}
            fg = macro_f1(ytrue, d0["y_pred"].values) - macro_f1(ytrue, d1["y_pred"].values)
            per_rep.append(dict(model=m, repeat=r, acc_P0=c0.mean(), acc_P1=c1.mean(), gap_acc=c0.mean() - c1.mean(),
                                gap_f1=fg, **{f"recall_gap_{c}": v for c, v in rec.items()}))
        if not reps:
            print(f"[skip] {m}: no complete repeat found")
            continue
        C0, C1 = np.array(C0), np.array(C1)                                # (R, P)
        gap_pt = (C0.sum(1) - C1.sum(1)) / N                               # (R,)
        gap_b = (W @ C0.T) / den[:, None] - (W @ C1.T) / den[:, None]       # (B, R)
        gaps_by_model[m] = (gap_b, gap_pt, reps)
        print(f"{m:15s} repeats {reps}  gaps(pp) {np.round(100 * gap_pt, 2).tolist()}")

    def summarize(name, gap_b, gap_pt, reps):
        R = gap_b.shape[1]
        mean_b = gap_b.mean(1)
        pick = rng.integers(0, R, size=(a.B, R))
        joint_b = np.take_along_axis(gap_b, pick, axis=1).mean(1)
        lo, hi = np.percentile(mean_b, [2.5, 97.5])
        jlo, jhi = np.percentile(joint_b, [2.5, 97.5])
        return dict(model=name, n_repeats=R, repeats=" ".join(map(str, reps)),
                    gap_mean_pp=100 * gap_pt.mean(), gap_sd_pp=100 * gap_pt.std(ddof=1) if R > 1 else np.nan,
                    gap_min_pp=100 * gap_pt.min(), gap_max_pp=100 * gap_pt.max(),
                    ci_patients_lo_pp=100 * lo, ci_patients_hi_pp=100 * hi,
                    ci_joint_lo_pp=100 * jlo, ci_joint_hi_pp=100 * jhi,
                    gap_each_repeat_pp=" ".join(f"{100 * g:.2f}" for g in gap_pt))

    for m, (gb, gp, reps) in gaps_by_model.items():
        rows.append(summarize(m, gb, gp, reps))
    # ALL: only repeats that exist for every model
    if gaps_by_model:
        common = sorted(set.intersection(*[set(v[2]) for v in gaps_by_model.values()]))
        if common:
            gb = np.mean([v[0][:, [v[2].index(r) for r in common]] for v in gaps_by_model.values()], axis=0)
            gp = np.mean([v[1][[v[2].index(r) for r in common]] for v in gaps_by_model.values()], axis=0)
            rows.append(summarize("ALL (mean of models)", gb, gp, common))

    res = pd.DataFrame(rows)
    pr = pd.DataFrame(per_rep)
    res.to_csv(out / "repeat_gap.csv", index=False)
    pr.to_csv(out / "repeat_gap_per_repeat.csv", index=False)
    if not pr.empty:
        cl = pr.groupby("model")[[f"recall_gap_{c}" for c in CLASSES] + ["gap_f1"]].agg(["mean", "std"]).mul(100)
        cl.to_csv(out / "repeat_gap_class_f1.csv")
        allm = pr.groupby("repeat")[[f"recall_gap_{c}" for c in CLASSES]].mean().mul(100)
        print("\nrecall gap (P0-P1, pp), mean over models, by repeat:\n", allm.round(2).to_string())

    L = ["# Leakage gap over repeated partitions", "",
         "gap = acc(P0) - acc(P1), pooled out-of-fold, in percentage points. CI(patients): bootstrap over patients only; "
         "CI(joint): patients and repeats resampled together.", "",
         "| model | repeats | gap mean | SD | min | max | CI patients | CI joint | each repeat |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in res.iterrows():
        L.append(f"| {r['model']} | {r['n_repeats']} | {r['gap_mean_pp']:.2f} | {r['gap_sd_pp']:.2f} | {r['gap_min_pp']:.2f} | "
                 f"{r['gap_max_pp']:.2f} | {r['ci_patients_lo_pp']:.2f} to {r['ci_patients_hi_pp']:.2f} | "
                 f"{r['ci_joint_lo_pp']:.2f} to {r['ci_joint_hi_pp']:.2f} | {r['gap_each_repeat_pp']} |")
    (out / "repeat_gap.md").write_text("\n".join(L) + "\n")
    print("\n" + "\n".join(L))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
