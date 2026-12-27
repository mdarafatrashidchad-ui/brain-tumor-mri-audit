#!/usr/bin/env python3
"""
02b_cv_splits.py -- adds 5-fold cross-validation splits for the two Figshare protocols to splits.csv.

  P0 (leaky)   : 5-fold stratified split of SLICES  (slices of one patient end up in different folds)
  P1 (grouped) : 5-fold stratified split of PATIENTS (every patient is in exactly one fold, slices stay together)

Fold k (k = 0..4) is stored in the columns  P0_s{10+k}  /  P1_s{10+k}  ("seed" ids 10..14), so that
03_train_eval.py can run them unchanged:   --protocols P0 P1 --seeds 10 11 12 13 14 --out <runs_cv>

For every fold: test = fold k (20 %);  validation = 10 % of all data (one of 8 inner folds of the remaining 80 %, grouped
by patient for P1);  train = the rest (70 %).  Across the 5 folds every Figshare slice (and every patient) is in the test
set exactly once, so the pooled out-of-fold predictions cover all 3,064 slices / 233 patients.

    & $py 02b_cv_splits.py --root F:\\btumor\\data

A copy of the old file is kept as splits_before_cv.csv; existing columns are not touched.
"""
import argparse, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

BASE = 10          # fold k -> seed id BASE + k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inner", type=int, default=8, help="inner folds of the training part; one becomes validation")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.root)
    f = root / "splits.csv"
    df = pd.read_csv(f, dtype={"patient": str})
    bak = root / "splits_before_cv.csv"
    if not bak.exists():
        shutil.copy(f, bak)
        print("backup ->", bak)

    idx = np.where(df["dataset"] == "figshare")[0]
    y = df.loc[idx, "class"].values
    grp = df.loc[idx, "group"].astype(str).values
    n = len(idx)
    for proto, grouped in (("P0", False), ("P1", True)):
        outer = np.full(n, -1)
        sp = (StratifiedGroupKFold(a.folds, shuffle=True, random_state=a.seed).split(np.zeros(n), y, grp) if grouped
              else StratifiedKFold(a.folds, shuffle=True, random_state=a.seed).split(np.zeros(n), y))
        for k, (_, te) in enumerate(sp):
            outer[te] = k
        assert (outer >= 0).all()
        for k in range(a.folds):
            lab = np.full(n, "", dtype=object)
            lab[outer == k] = "test"
            tr = np.where(outer != k)[0]
            ysub, gsub = y[tr], grp[tr]
            sp2 = (StratifiedGroupKFold(a.inner, shuffle=True, random_state=a.seed + 1 + k).split(np.zeros(len(tr)), ysub, gsub) if grouped
                   else StratifiedKFold(a.inner, shuffle=True, random_state=a.seed + 1 + k).split(np.zeros(len(tr)), ysub))
            _, va = next(iter(sp2))
            lab[tr] = "train"
            lab[tr[va]] = "val"
            df.loc[df.index[idx], f"{proto}_s{BASE + k}"] = lab

    # ---- checks + report ---------------------------------------------------
    L = ["# 5-fold CV splits for the Figshare protocols", "",
         f"Seed {a.seed}; test = 20 %, validation = 10 %, train = 70 % per fold. Fold k is stored as seed id {BASE}+k.", ""]
    ok = True
    for proto in ("P0", "P1"):
        L += [f"## {proto} ({'patient-grouped' if proto == 'P1' else 'random slice'})", "",
              "| fold | train | val | test | test patients | test glioma / meningioma / pituitary | test patients also in train |", "|---|---|---|---|---|---|---|"]
        tested = pd.Series(0, index=df.index[idx])
        for k in range(a.folds):
            col = f"{proto}_s{BASE + k}"
            d = df.loc[df.index[idx]]
            tr, va, te = (d[d[col] == s] for s in ("train", "val", "test"))
            tested[te.index] += 1
            pt_overlap = len(set(te["group"]) & set(tr["group"]))
            vc = te["class"].value_counts()
            L.append(f"| {k} | {len(tr)} | {len(va)} | {len(te)} | {te['group'].nunique()} | "
                     f"{vc.get('glioma', 0)} / {vc.get('meningioma', 0)} / {vc.get('pituitary', 0)} | {pt_overlap} |")
            if proto == "P1":
                bad = (set(te["group"]) & set(tr["group"])) | (set(te["group"]) & set(va["group"])) | (set(va["group"]) & set(tr["group"]))
                if bad:
                    ok = False
                    print(f"!! {proto} fold {k}: {len(bad)} patients in more than one part")
        if not (tested == 1).all():
            ok = False
            print(f"!! {proto}: not every slice is tested exactly once")
        L.append("")
    (root / "cv_splits_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    if not ok:
        sys.exit("CHECK FAILED -- splits.csv NOT written")
    df.to_csv(f, index=False)
    print("written", f)


if __name__ == "__main__":
    main()
