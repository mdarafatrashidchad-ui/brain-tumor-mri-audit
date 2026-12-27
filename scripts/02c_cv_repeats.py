#!/usr/bin/env python3
"""
02c_cv_repeats.py -- extra, independent 5-fold partitions of the Figshare protocols (reviewer R7-1).

02b_cv_splits.py made ONE partition (seed 0) and stored fold k as seed id 10+k.  This script adds R more partitions
with the same logic (P0 = stratified slice folds, P1 = patient-grouped stratified folds, test 20 % / val 10 % / train 70 %),
each from a different random state, and stores them as new columns of splits.csv:

    repeat r = 1, 2, ...   ->   fold k is seed id  10*(r+1) + k      (r=1: 20..24, r=2: 30..34, r=3: 40..44, r=4: 50..54)

Existing columns are never touched.  A copy of splits.csv is kept as splits_before_repeats.csv.
Repeats that already exist are skipped, so the script can be run again safely.

    F:\\btumor\\venv\\Scripts\\python.exe 02c_cv_repeats.py --root F:\\btumor\\data --repeats 4
"""
import argparse, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


def split_once(y, grp, grouped, folds, inner, seed):
    """Return an array with 'train'/'val'/'test' for every fold: dict k -> label array, plus the outer fold id."""
    n = len(y)
    outer = np.full(n, -1)
    sp = (StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(np.zeros(n), y, grp) if grouped
          else StratifiedKFold(folds, shuffle=True, random_state=seed).split(np.zeros(n), y))
    for k, (_, te) in enumerate(sp):
        outer[te] = k
    assert (outer >= 0).all()
    labels = {}
    for k in range(folds):
        lab = np.full(n, "", dtype=object)
        lab[outer == k] = "test"
        tr = np.where(outer != k)[0]
        sp2 = (StratifiedGroupKFold(inner, shuffle=True, random_state=seed + 1 + k).split(np.zeros(len(tr)), y[tr], grp[tr]) if grouped
               else StratifiedKFold(inner, shuffle=True, random_state=seed + 1 + k).split(np.zeros(len(tr)), y[tr]))
        _, va = next(iter(sp2))
        lab[tr] = "train"
        lab[tr[va]] = "val"
        labels[k] = lab
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--repeats", type=int, default=4, help="number of NEW partitions (repeat ids 1..R)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inner", type=int, default=8)
    a = ap.parse_args()
    root = Path(a.root)
    f = root / "splits.csv"
    df = pd.read_csv(f, dtype=str, keep_default_na=False)
    bak = root / "splits_before_repeats.csv"
    if not bak.exists():
        shutil.copy(f, bak)
        print("backup ->", bak)

    idx = np.where(df["dataset"] == "figshare")[0]
    y = df.loc[idx, "class"].values
    grp = df.loc[idx, "group"].astype(str).values
    ok = True
    L = ["# Extra 5-fold partitions (P0 random slice, P1 patient-grouped)", "",
         "Repeat r, fold k is stored as seed id 10*(r+1)+k.  Repeat 0 is the original partition (seed ids 10..14).", ""]
    added = 0
    for r in range(1, a.repeats + 1):
        base = 10 * (r + 1)
        cols = [f"{p}_s{base + k}" for p in ("P0", "P1") for k in range(a.folds)]
        if all(c in df.columns for c in cols):
            print(f"[skip] repeat {r}: columns already present ({cols[0]}..{cols[-1]})")
            continue
        seed = 1000 * r
        L += [f"## Repeat {r} (random_state {seed}, seed ids {base}..{base + a.folds - 1})", "",
              "| protocol | fold | train | val | test | test patients also in train |", "|---|---|---|---|---|---|"]
        for proto, grouped in (("P0", False), ("P1", True)):
            labels = split_once(y, grp, grouped, a.folds, a.inner, seed)
            tested = np.zeros(len(idx), int)
            for k in range(a.folds):
                lab = labels[k]
                col = np.full(len(df), "", dtype=object)
                col[idx] = lab
                df[f"{proto}_s{base + k}"] = col
                tr, va, te = (set(grp[lab == s]) for s in ("train", "val", "test"))
                tested += (lab == "test")
                L.append(f"| {proto} | {k} | {(lab == 'train').sum()} | {(lab == 'val').sum()} | {(lab == 'test').sum()} | {len(te & tr)} |")
                if proto == "P1" and ((te & tr) or (te & va) or (va & tr)):
                    ok = False
                    print(f"!! repeat {r} {proto} fold {k}: a patient is in more than one part")
                # every class must be present in every part
                for s in ("train", "val", "test"):
                    if len(set(y[lab == s])) != len(set(y)):
                        ok = False
                        print(f"!! repeat {r} {proto} fold {k}: a class is missing in {s}")
            if not (tested == 1).all():
                ok = False
                print(f"!! repeat {r} {proto}: not every slice is tested exactly once")
        L.append("")
        added += 1
    (root / "cv_repeats_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    if not ok:
        sys.exit("CHECK FAILED -- splits.csv NOT written")
    if added:
        tmp = root / "splits.csv.tmp"
        df.to_csv(tmp, index=False)
        tmp.replace(f)
        print("written", f, f"(+{added} repeats)")
    else:
        print("nothing to add")


if __name__ == "__main__":
    main()
