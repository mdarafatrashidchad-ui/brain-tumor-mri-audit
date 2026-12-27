#!/usr/bin/env python3
"""
07b_lr_control.py -- learning-rate control for the pretraining ablation (P1, 5-fold CV). No GPU.

Three initialisations of the same architectures, same folds and recipe:
    ImageNet, lr 3e-4   (<runs_cv>)
    random,   lr 1e-3   (<scratch_cv>)       -- the from-scratch recipe used for every scratch model
    random,   lr 3e-4   (<scratch_lr_cv>)    -- same learning rate as the ImageNet runs
Question: is the ImageNet advantage on the external set explained by the different learning rate?
Paired cluster bootstrap (patients for the internal pooled out-of-fold set, BDNeuro near-duplicate groups for the external
set), one resample shared by all variants.  Uses the helpers of 07_pretrain_ablation.py.

    & $py 07b_lr_control.py --splits F:\\btumor\\data\\splits.csv --runs_cv F:\\btumor\\runs_cv --scratch_cv F:\\btumor\\runs_scratch_cv ^
          --scratch_lr_cv F:\\btumor\\runs_scratch_lr3e4_cv --out F:\\btumor\\results_ablation\\lr_control
"""
import argparse, importlib.util, json
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("abl", here / "07_pretrain_ablation.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
ARCH, NAMES = A.ARCH, A.NAMES
VARS = [("imagenet_lr3e-4", "runs_cv"), ("random_lr1e-3", "scratch_cv"), ("random_lr3e-4", "scratch_lr_cv")]
LAB = {"imagenet_lr3e-4": "ImageNet, lr 3e-4", "random_lr1e-3": "random, lr 1e-3", "random_lr3e-4": "random, lr 3e-4"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True)
    ap.add_argument("--runs_cv", required=True)
    ap.add_argument("--scratch_cv", required=True)
    ap.add_argument("--scratch_lr_cv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cv_seeds", nargs="+", type=int, default=[10, 11, 12, 13, 14])
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    sdf = pd.read_csv(a.splits, usecols=["uid", "group"], low_memory=False)
    gmap = dict(zip(sdf["uid"].astype(str), sdf["group"].astype(str)))
    W_cache = {}

    def weights(key, C):
        if key not in W_cache:
            W_cache[key] = rng.multinomial(C, np.full(C, 1 / C), size=a.B).astype(float)
        return W_cache[key]

    res, reps, eps = [], {}, []
    for st, fname in (("internal", "pred_test.csv"), ("external", "pred_ext.csv")):
        for m in ARCH:
            for v, attr in VARS:
                base = Path(getattr(a, attr)) / "P1" / m
                D = {s: pd.read_csv(base / f"s{s}" / fname) for s in a.cv_seeds}
                classes = [c[2:] for c in D[a.cv_seeds[0]].columns if c.startswith("p_")]
                K = len(classes)
                if st == "internal":
                    q = pd.concat(D.values(), ignore_index=True)
                    assert q["uid"].is_unique
                    g = q["uid"].astype(str).map(gmap)
                    keys = np.array(sorted(g.unique()))
                    S = A.conf_from(q, classes, pd.Index(keys).get_indexer(g), len(keys))
                    W = weights(("int", tuple(keys)), len(keys))
                    pt, rep = A.metrics(S.sum(0), K), A.metrics(W @ S, K)
                else:
                    pts, rps = [], []
                    for s, q in D.items():
                        g = q["uid"].astype(str).map(gmap)
                        keys = np.array(sorted(g.unique()))
                        S = A.conf_from(q, classes, pd.Index(keys).get_indexer(g), len(keys))
                        W = weights(("ext", tuple(keys)), len(keys))
                        pts.append(A.metrics(S.sum(0), K)); rps.append(A.metrics(W @ S, K))
                    pt, rep = np.mean(pts, 0), np.mean(rps, 0)
                reps[(st, m, v)] = rep
                for k, met in enumerate(A.MET):
                    lo, hi = np.percentile(rep[:, k], [2.5, 97.5])
                    res.append(dict(set=st, model=m, init=v, metric=met, value=pt[k], lo=lo, hi=hi))
                if st == "internal":
                    e = [json.load(open(base / f"s{s}" / "metrics.json")).get("epochs_run") for s in a.cv_seeds
                         if (base / f"s{s}" / "metrics.json").exists()]
                    eps.append(dict(model=m, init=v, epochs=np.mean(e) if e else np.nan, hit30=sum(x >= 30 for x in e), n=len(e)))
    R = pd.DataFrame(res)
    R.to_csv(out / "lr_control_metrics.csv", index=False)
    C = []
    for st in ("internal", "external"):
        for k, met in enumerate(A.MET):
            for m in ARCH + ["mean"]:
                for v1, v2 in (("imagenet_lr3e-4", "random_lr3e-4"), ("imagenet_lr3e-4", "random_lr1e-3"), ("random_lr1e-3", "random_lr3e-4")):
                    if m == "mean":
                        r1 = np.mean([reps[(st, x, v1)] for x in ARCH], 0); r2 = np.mean([reps[(st, x, v2)] for x in ARCH], 0)
                        p1 = R[(R.set == st) & (R.init == v1) & (R.metric == met)]["value"].mean()
                        p2 = R[(R.set == st) & (R.init == v2) & (R.metric == met)]["value"].mean()
                    else:
                        r1, r2 = reps[(st, m, v1)], reps[(st, m, v2)]
                        p1 = R[(R.set == st) & (R.model == m) & (R.init == v1) & (R.metric == met)]["value"].iloc[0]
                        p2 = R[(R.set == st) & (R.model == m) & (R.init == v2) & (R.metric == met)]["value"].iloc[0]
                    d = r1[:, k] - r2[:, k]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    C.append(dict(set=st, metric=met, model=m, contrast=f"{LAB[v1]} - {LAB[v2]}", diff=p1 - p2, lo=lo, hi=hi,
                                  p_boot=min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
    CT = pd.DataFrame(C)
    CT.to_csv(out / "lr_control_contrasts.csv", index=False)
    E = pd.DataFrame(eps)
    cell = lambda st, m, v, met="acc": (lambda r: f"{r['value']:.1f} [{r['lo']:.1f}, {r['hi']:.1f}]")(
        R[(R.set == st) & (R.model == m) & (R.init == v) & (R.metric == met)].iloc[0])
    L = ["# Learning-rate control for the pretraining ablation (auto-generated by 07b_lr_control.py)", "",
         f"P1, pooled 5-fold CV (internal, 3,064 slices) and de-duplicated BDNeuro (external, 1,175). Accuracy %, 95% paired cluster bootstrap (B={a.B}).", "",
         "| model | init / lr | internal acc | external acc | internal macro-F1 | external macro-F1 | mean epochs (runs at 30) |", "|---|---|---|---|---|---|---|"]
    for m in ARCH:
        for v, _ in VARS:
            e = E[(E.model == m) & (E.init == v)].iloc[0]
            L.append(f"| {NAMES[m]} | {LAB[v]} | {cell('internal', m, v)} | {cell('external', m, v)} | {cell('internal', m, v, 'macro_f1')} | "
                     f"{cell('external', m, v, 'macro_f1')} | {e['epochs']:.1f} ({int(e['hit30'])}/{int(e['n'])}) |")
    L += ["", "## Paired differences (percentage points, accuracy)", "", "| set | model | contrast | difference [95% CI] | p |", "|---|---|---|---|---|"]
    for _, r in CT[CT.metric == "acc"].iterrows():
        L.append(f"| {r['set']} | {NAMES.get(r['model'], '**mean of 3**')} | {r['contrast']} | {r['diff']:.1f} [{r['lo']:.1f}, {r['hi']:.1f}] | {r['p_boot']:.4f} |")
    L += ["", "Macro-F1 contrasts are in lr_control_contrasts.csv. Epochs = epochs actually run (30 = budget; early stopping patience 8)."]
    (out / "lr_control.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("done ->", out)


if __name__ == "__main__":
    main()
