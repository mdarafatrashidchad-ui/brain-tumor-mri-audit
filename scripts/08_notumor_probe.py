#!/usr/bin/env python3
"""
08_notumor_probe.py -- what do the 3-class Figshare models say when there is NO tumour at all?
(Supporting evidence for the question "is glioma a fallback class?".)

The P1 models only know glioma / meningioma / pituitary.  We show them tumour-free brain MRI slices that they never saw:
    Kaggle v2 'notumor' images (exact duplicates dropped)  and  BDNeuro 'notumor' images of the clean external set (P3).
For every model / fold we record which class is predicted and how confident the model is.  If 'glioma' is chosen far more
often than its share in the Figshare training data (46.5 % of slices), glioma behaves as the default "no visible
meningioma / pituitary cue" class.  Caveat: these images come from other sources (domain shift), so this is supporting
evidence only.

Stages:  predict (GPU, saved model.pt files)  ->  stats (CPU).  No training, splits.csv is not modified.

    & $py 08_notumor_probe.py --root F:\\btumor\\data --runs_cv F:\\btumor\\runs_cv --scratch_cv F:\\btumor\\runs_scratch_cv --out F:\\btumor\\results_notumor
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

NAMES = {"arch2": "Baseline-A", "arch5": "Baseline-B", "msdse": "MSD-SE", "mobilenetv3s": "MobileNetV3-S",
         "efficientnetb0": "EfficientNet-B0", "resnet18": "ResNet18"}
ARCH = ["mobilenetv3s", "efficientnetb0", "resnet18"]
CLASSES = ["glioma", "meningioma", "pituitary"]


def probe_rows(df):
    sel_k = (df["dataset"] == "kaggle") & (df["class"] == "notumor") & ~df["exact_dup_dropped"].astype(str).str.lower().eq("true")
    sel_b = (df["dataset"] == "bdneuro") & (df["class"] == "notumor") & (df["P3"] == "external")
    return df[sel_k | sel_b].copy()


def run_list(a):
    L = []
    for m in a.models:
        for s in a.cv_seeds:
            L.append((m, "imagenet" if m in ARCH else "random", Path(a.runs_cv) / "P1" / m / f"s{s}", s))
    if a.scratch_cv:
        for m in ARCH:
            for s in a.cv_seeds:
                L.append((m, "random", Path(a.scratch_cv) / "P1" / m / f"s{s}", s))
    return L


def stage_predict(a, df, out):
    import torch
    import btcommon as B
    dev = a.device or B.pick_device()
    rows = probe_rows(df)
    print(f"probe images: {len(rows)}  ({rows.groupby('dataset').size().to_dict()})")
    pdir = out / "preds"
    pdir.mkdir(parents=True, exist_ok=True)
    X = None
    for m, init, rdir, s in run_list(a):
        f = pdir / f"{m}_{init}_s{s}.csv"
        if f.exists():
            continue
        if not (rdir / "model.pt").exists():
            print("[missing]", rdir / "model.pt")
            continue
        ck = torch.load(rdir / "model.pt", map_location="cpu")
        if X is None or X.shape[1] != ck["img"]:
            X = B.load_subset(a.root, df, rows, ck["img"])
        model = B.build_model(ck["model"], len(ck["classes"]), ck["img"], pretrained=False)
        model.load_state_dict(ck["state_dict"])
        model = model.to(dev).eval()
        pr = []
        with torch.no_grad():
            for i in range(0, len(X), 64):
                xb = B.prep(torch.from_numpy(np.ascontiguousarray(X[i:i + 64])).to(dev), dev, train=False)
                pr.append(torch.softmax(model(xb), 1).float().cpu())
        pr = torch.cat(pr).numpy()
        p = pd.DataFrame(pr, columns=[f"p_{c}" for c in ck["classes"]])
        p.insert(0, "y_pred", [ck["classes"][i] for i in pr.argmax(1)])
        p.insert(0, "dataset", rows["dataset"].values)
        p.insert(0, "uid", rows["uid"].values)
        p.to_csv(f, index=False)
        del model
        if dev == "xpu":
            torch.xpu.empty_cache()
        print(f"{m}/{init}/s{s}: " + ", ".join(f"{c} {np.mean(p.y_pred == c) * 100:.1f}%" for c in ck["classes"]))


def stage_stats(a, df, out):
    rng = np.random.default_rng(0)
    rows = probe_rows(df)
    gmap = dict(zip(df["uid"].astype(str), df["group"].astype(str)))
    fig = df[df["dataset"] == "figshare"]
    prior = (fig["class"].value_counts(normalize=True) * 100).reindex(CLASSES)
    res, W_cache = [], {}
    for subset in ("all", "kaggle", "bdneuro"):
        uids = rows["uid"].astype(str) if subset == "all" else rows.loc[rows["dataset"] == subset, "uid"].astype(str)
        uids = set(uids)
        groups = sorted({gmap[u] for u in uids})
        gi = {g: i for i, g in enumerate(groups)}
        C = len(groups)
        W = rng.multinomial(C, np.full(C, 1 / C), size=a.B).astype(float)
        by = {}
        for m, init, rdir, s in run_list(a):
            f = out / "preds" / f"{m}_{init}_s{s}.csv"
            if not f.exists():
                continue
            p = pd.read_csv(f)
            p = p[p["uid"].astype(str).isin(uids)]
            cl = p["uid"].astype(str).map(gmap).map(gi).to_numpy()
            n_c = np.bincount(cl, minlength=C).astype(float)
            st = {c: np.bincount(cl, (p["y_pred"] == c).to_numpy(float), C) for c in CLASSES}
            st["conf"] = np.bincount(cl, p[[f"p_{c}" for c in CLASSES]].max(axis=1).to_numpy(float), C)
            by.setdefault((m, init), []).append((st, n_c, len(p)))
        for (m, init), lst in by.items():
            for key in CLASSES + ["conf"]:
                pt = np.mean([st[key].sum() / n_c.sum() for st, n_c, _ in lst]) * 100
                rep = np.mean([(W @ st[key]) / np.maximum(W @ n_c, 1) for st, n_c, _ in lst], 0) * 100
                lo, hi = np.percentile(rep, [2.5, 97.5])
                r = dict(subset=subset, model=m, init=init, folds=len(lst), n=lst[0][2],
                         metric=("pred_" + key) if key != "conf" else "mean_max_prob", value=pt, lo=lo, hi=hi)
                if key in CLASSES:
                    d_ = rep - prior[key]
                    r["minus_train_share"] = pt - prior[key]
                    r["mts_lo"], r["mts_hi"] = np.percentile(d_, [2.5, 97.5])
                res.append(r)
    R = pd.DataFrame(res)
    R.to_csv(out / "notumor_summary.csv", index=False)
    L = ["# Tumour-free slices shown to the 3-class P1 models (auto-generated by 08_notumor_probe.py)", "",
         "Kaggle v2 'notumor' (exact duplicates dropped) + BDNeuro 'notumor' of the clean external set. Mean over the 5 CV "
         f"folds; 95% CI: cluster bootstrap over near-duplicate groups (B={a.B}).",
         "Share of each class in the Figshare training data: " + ", ".join(f"{c} {prior[c]:.1f}%" for c in CLASSES) + ".", ""]
    for subset in ("all", "kaggle", "bdneuro"):
        q = R[R.subset == subset]
        if q.empty:
            continue
        L += [f"## {subset} (n = {int(q['n'].iloc[0])})", "",
              "| model | init | predicted glioma | predicted meningioma | predicted pituitary | glioma minus training share | mean max prob |",
              "|---|---|---|---|---|---|---|"]
        for (m, init), g in q.groupby(["model", "init"], sort=False):
            g = g.set_index("metric")
            c = lambda k: f"{g.loc[k, 'value']:.1f} [{g.loc[k, 'lo']:.1f}, {g.loc[k, 'hi']:.1f}]"
            gl = g.loc["pred_glioma"]
            L.append(f"| {NAMES[m]} | {init} | {c('pred_glioma')} | {c('pred_meningioma')} | {c('pred_pituitary')} | "
                     f"{gl['minus_train_share']:+.1f} [{gl['mts_lo']:+.1f}, {gl['mts_hi']:+.1f}] | {c('mean_max_prob')} |")
        L.append("")
    L += ["Caveat: the probe images come from other sources than the training data (domain shift); a forced 3-class model "
          "must pick some class, so this shows the models' default, not a diagnostic ability."]
    (out / "notumor_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("done ->", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--runs_cv", required=True, help="CV runs (ImageNet torchvision models + small scratch models)")
    ap.add_argument("--scratch_cv", default=None, help="CV runs of the random-init torchvision models (optional)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=list(NAMES), choices=list(NAMES))
    ap.add_argument("--cv_seeds", nargs="+", type=int, default=[10, 11, 12, 13, 14])
    ap.add_argument("--stage", choices=["all", "predict", "stats"], default="all")
    ap.add_argument("--device", default=None)
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(Path(a.root) / "splits.csv", dtype={"patient": str}, low_memory=False)
    if a.stage in ("all", "predict"):
        stage_predict(a, df, out)
    if a.stage in ("all", "stats"):
        stage_stats(a, df, out)


if __name__ == "__main__":
    main()
