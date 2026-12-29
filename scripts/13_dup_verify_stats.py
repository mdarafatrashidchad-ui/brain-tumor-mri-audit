#!/usr/bin/env python3
"""
13_dup_verify_stats.py -- false-match rate of the near-duplicate rule from the labelled sample
                          (labeling and review procedure: Section III-B of the paper).

Inputs : review/dup_check/labels.csv  (pair_id, label in S/D/U)   and   key_DO_NOT_OPEN_before_labelling.csv
Output : review/dup_check/verification_summary.md  (+ .csv)

Definitions
  S = same image (same slice; only resize, crop, contrast or file format differ)   -> a true duplicate
  D = different image (different slice or different subject)                       -> a false match
  U = cannot tell                                                                  -> reported separately
false-match rate = D / (S + D) per distance bin, with a 95 % Wilson interval.  The overall rate re-weights the bins by the number
of BDNeuro images that fall in each bin (stratified estimate), interval by bootstrap over the labelled pairs inside each bin.
Exact byte-identical copies are not sampled (they are duplicates by definition).

    F:\\btumor\\venv\\Scripts\\python.exe 13_dup_verify_stats.py --dir F:\\btumor\\review\\dup_check
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def wilson(k, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--labels", default="labels.csv")
    ap.add_argument("--B", type=int, default=10000)
    a = ap.parse_args()
    d = Path(a.dir)
    lab = pd.read_csv(d / a.labels, dtype=str, keep_default_na=False)
    key = pd.read_csv(d / "key_DO_NOT_OPEN_before_labelling.csv", dtype={"pair_id": str}, keep_default_na=False)
    lab["label"] = lab["label"].str.strip().str.upper()
    m = key.merge(lab[["pair_id", "label"]], on="pair_id", how="left")
    bad = m[~m["label"].isin(["S", "D", "U"])]
    if len(bad):
        raise SystemExit(f"{len(bad)} pairs have no valid label (S/D/U): pair_id {bad['pair_id'].head(10).tolist()} ...")
    rows = []
    rng = np.random.default_rng(11)
    order = ["0-2", "3-4", "5-6"]
    pop = {}
    for b in order:
        g = m[m["bin"] == b]
        S, D, U = [int((g["label"] == x).sum()) for x in "SDU"]
        lo, hi = wilson(D, S + D)
        pop[b] = int(g["pop_bin_n"].iloc[0]) if len(g) else 0
        rows.append(dict(bin=b, population=pop[b], labelled=len(g), S=S, D=D, U=U, false_match_rate=D / (S + D) if S + D else np.nan,
                         ci_lo=lo, ci_hi=hi, label_agrees_rate=g["label_agrees"].astype(str).str.lower().eq("true").mean() if len(g) else np.nan))
    t = pd.DataFrame(rows)
    use = t[(t["S"] + t["D"]) > 0]
    w = use["population"].values / use["population"].sum()
    p = use["false_match_rate"].values
    overall = float((w * p).sum())
    boots = []
    arrs = {b: (m[(m["bin"] == b) & m["label"].isin(["S", "D"])]["label"] == "D").values.astype(float) for b in use["bin"]}
    for _ in range(a.B):
        boots.append(sum(wi * rng.choice(arrs[b], len(arrs[b])).mean() for wi, b in zip(w, use["bin"])))
    olo, ohi = np.percentile(boots, [2.5, 97.5])
    pooled_D = int(t["D"].sum())
    pooled_n = int((t["S"] + t["D"]).sum())
    t.to_csv(d / "verification_summary.csv", index=False)
    L = ["# Visual check of near-duplicate pairs", "",
         "| d (max Hamming) | BDNeuro images in bin | labelled | same (S) | different (D) | unsure (U) | false-match rate | 95 % Wilson CI | label agreement |",
         "|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        L.append(f"| {r['bin']} | {r['population']} | {r['labelled']} | {r['S']} | {r['D']} | {r['U']} | "
                 f"{100 * r['false_match_rate']:.1f} % | {100 * r['ci_lo']:.1f} to {100 * r['ci_hi']:.1f} % | {100 * r['label_agrees_rate']:.0f} % |")
    L += ["", f"Overall false-match rate (bins re-weighted by population): {100 * overall:.1f} % (95 % bootstrap CI {100 * olo:.1f} to {100 * ohi:.1f} %).",
          f"Unweighted: {pooled_D} different of {pooled_n} decided pairs; unsure: {int(t['U'].sum())} of {int(t['labelled'].sum())}.", "",
          "A pair counts as a false match when the two images are visibly different. Whether two different images come from the same "
          "patient cannot be read off the picture, so this rate is a visual same-image check, not a patient-identity check."]
    txt = "\n".join(L) + "\n"
    (d / "verification_summary.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
