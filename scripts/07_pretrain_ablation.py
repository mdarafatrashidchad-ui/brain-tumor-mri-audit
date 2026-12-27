#!/usr/bin/env python3
"""
07_pretrain_ablation.py -- step "ga": is the advantage of the torchvision models due to ImageNet pretraining or to the
architecture?  No GPU; reads the predictions written by 03_train_eval.py.

Compared (same architecture, same folds / seeds, same recipe -- only the initialisation differs):
    ImageNet init   : <runs_cv>/P1/<m>/s10..14   and  <runs>/P2/<m>/s0..2
    random init     : <scratch_cv>/P1/<m>/s10..14 and <scratch>/P2/<m>/s0..2   (03 ... --no_pretrained)
  for m in MobileNetV3-S, EfficientNet-B0, ResNet18; the small scratch models (Baseline-A/B, MSD-SE) are shown as reference.

Sets: internal test (P1: pooled out-of-fold over the 5 folds = all 3,064 Figshare slices; P2: Kaggle test split of each
seed) and the de-duplicated BDNeuro external set (1,175 images for P1, 1,398 for P2; mean over folds / seeds).

Statistics: cluster bootstrap (P1 internal: patients; P2 internal: near-duplicate groups; external: BDNeuro
near-duplicate groups). ONE weight matrix per evaluation set, shared by every model and both initialisations, so all
differences are paired. Accuracy and macro-F1 with 95% percentile CIs; two-sided bootstrap p for ImageNet - random with
Holm correction over the 12 primary contrasts. ECE is a point estimate.

    & $py 07_pretrain_ablation.py --splits F:\\btumor\\data\\splits.csv --runs_cv F:\\btumor\\runs_cv --runs F:\\btumor\\runs ^
          --scratch_cv F:\\btumor\\runs_scratch_cv --scratch F:\\btumor\\runs_scratch --out F:\\btumor\\results_ablation
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

NAMES = {"arch2": "Baseline-A", "arch5": "Baseline-B", "msdse": "MSD-SE", "mobilenetv3s": "MobileNetV3-S",
         "efficientnetb0": "EfficientNet-B0", "resnet18": "ResNet18"}
ARCH = ["mobilenetv3s", "efficientnetb0", "resnet18"]
REF = ["arch2", "arch5", "msdse"]
MET = ["acc", "macro_f1"]
INIT_LABEL = {"imagenet": "ImageNet (lr 3e-4)", "random": "random (lr 1e-3)", "random_lr": "random (lr 3e-4)"}


def conf_from(q, classes, cl, C):
    K = len(classes)
    ci = {c: i for i, c in enumerate(classes)}
    y = q["y_true"].map(ci).to_numpy()
    p = q["y_pred"].map(ci).to_numpy()
    return np.bincount(cl * K * K + y * K + p, minlength=C * K * K).reshape(C, K * K).astype(float)


def metrics(cm, K):
    cm = cm.reshape(cm.shape[:-1] + (K, K))
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    rows, cols, n = cm.sum(-1), cm.sum(-2), cm.sum((-1, -2))
    acc = tp.sum(-1) / np.maximum(n, 1)
    f1 = 2 * tp / np.maximum(rows + cols, 1e-12)
    present = rows > 0
    mf1 = np.where(present, f1, 0).sum(-1) / np.maximum(present.sum(-1), 1)
    return np.stack([acc, mf1], -1) * 100


def ece(q, classes, bins=15):
    P = q[[f"p_{c}" for c in classes]].to_numpy()
    conf, pred = P.max(1), P.argmax(1)
    y = q["y_true"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True)
    ap.add_argument("--runs_cv", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--scratch_cv", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--scratch_lr_cv", default=None, help="optional: P1 CV runs of random-init models trained with lr 3e-4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cv_seeds", nargs="+", type=int, default=[10, 11, 12, 13, 14])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--no_figs", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    sdf = pd.read_csv(a.splits, usecols=["uid", "group"], low_memory=False)
    gmap = dict(zip(sdf["uid"].astype(str), sdf["group"].astype(str)))

    variants = [(m, "imagenet") for m in ARCH] + [(m, "random") for m in ARCH] + [(m, "random") for m in REF]
    if a.scratch_lr_cv:                      # lr-matched control: random init trained with the ImageNet learning rate
        variants += [(m, "random_lr") for m in ARCH]

    def rdir(P, m, init, s):
        if init == "random_lr":
            return Path(a.scratch_lr_cv if P == "P1" else "__none__") / P / m / f"s{s}"
        if P == "P1":
            base = a.scratch_cv if (init == "random" and m in ARCH) else a.runs_cv
        else:
            base = a.scratch if (init == "random" and m in ARCH) else a.runs
        return Path(base) / P / m / f"s{s}"

    W_cache = {}

    def weights(key, C):
        if key not in W_cache:
            W_cache[key] = rng.multinomial(C, np.full(C, 1 / C), size=a.B).astype(float)
        return W_cache[key]

    res, reps, info = [], {}, []
    for P, seeds in (("P1", a.cv_seeds), ("P2", a.seeds)):
        for st in ("internal", "external"):
            fname = "pred_test.csv" if st == "internal" else "pred_ext.csv"
            for m, init in variants:
                D = {}
                for s in seeds:
                    f = rdir(P, m, init, s) / fname
                    if not f.exists():
                        print("[missing]", f)
                        D = None
                        break
                    D[s] = pd.read_csv(f)
                if D is None:
                    continue
                classes = [c[2:] for c in D[seeds[0]].columns if c.startswith("p_")]
                K = len(classes)
                if P == "P1" and st == "internal":           # pooled out-of-fold
                    q = pd.concat(D.values(), ignore_index=True)
                    assert q["uid"].is_unique, "a slice appears in two test folds"
                    groups = q["uid"].astype(str).map(gmap)
                    keys = np.array(sorted(groups.unique()))
                    cl = pd.Index(keys).get_indexer(groups)
                    S = conf_from(q, classes, cl, len(keys))
                    W = weights(("P1int", tuple(keys)), len(keys))
                    pt, rep = metrics(S.sum(0), K), metrics(W @ S, K)
                    e = ece(q, classes)
                    n = len(q)
                else:
                    pts, rps, es = [], [], []
                    for s, q in D.items():
                        groups = q["uid"].astype(str).map(gmap)
                        keys = np.array(sorted(groups.unique()))
                        cl = pd.Index(keys).get_indexer(groups)
                        S = conf_from(q, classes, cl, len(keys))
                        W = weights((P, st, s if st == "internal" else "ext", tuple(keys)), len(keys))
                        pts.append(metrics(S.sum(0), K))
                        rps.append(metrics(W @ S, K))
                        es.append(ece(q, classes))
                    pt, rep, e, n = np.mean(pts, 0), np.mean(rps, 0), float(np.mean(es)), len(q)
                reps[(P, st, m, init)] = rep
                for k, met in enumerate(MET):
                    lo, hi = np.percentile(rep[:, k], [2.5, 97.5])
                    res.append(dict(protocol=P, set=st, model=m, init=init, metric=met, value=pt[k], lo=lo, hi=hi, n=n))
                res.append(dict(protocol=P, set=st, model=m, init=init, metric="ece", value=e, lo=np.nan, hi=np.nan, n=n))
                # training info
                ep = []
                for s in seeds:
                    mf = rdir(P, m, init, s) / "metrics.json"
                    if mf.exists():
                        j = json.load(open(mf))
                        ep.append(j.get("epochs_run", np.nan))
                if st == "internal":
                    info.append(dict(protocol=P, model=m, init=init, epochs_mean=np.mean(ep) if ep else np.nan,
                                     epochs_max_hits=int(np.sum(np.array(ep) >= 30)) if ep else np.nan,
                                     runs_found=len(ep), runs=len(seeds)))
    R = pd.DataFrame(res)
    R.to_csv(out / "ablation_metrics.csv", index=False)
    pd.DataFrame(info).to_csv(out / "ablation_training.csv", index=False)

    # ---------------------------------------------------------------- contrasts
    C = []

    def add(name, P, st, k, r1, r2, pt1, pt2, primary=False):
        d = r1[:, k] - r2[:, k]
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        C.append(dict(contrast=name, protocol=P, set=st, metric=MET[k], diff=pt1 - pt2, lo=lo, hi=hi, p_boot=p, primary=primary))

    def val(P, st, m, init, met):
        r = R[(R.protocol == P) & (R.set == st) & (R.model == m) & (R.init == init) & (R.metric == met)]
        return float(r["value"].iloc[0])

    for P in ("P1", "P2"):
        for st in ("internal", "external"):
            for k, met in enumerate(MET):
                for m in ARCH:
                    if (P, st, m, "imagenet") in reps and (P, st, m, "random") in reps:
                        add(f"{NAMES[m]}: ImageNet - random", P, st, k, reps[(P, st, m, "imagenet")], reps[(P, st, m, "random")],
                            val(P, st, m, "imagenet", met), val(P, st, m, "random", met), primary=(met == "acc"))
                for m in ARCH:
                    if (P, st, m, "random_lr") in reps:
                        add(f"{NAMES[m]}: ImageNet - random (lr 3e-4)", P, st, k, reps[(P, st, m, "imagenet")], reps[(P, st, m, "random_lr")],
                            val(P, st, m, "imagenet", met), val(P, st, m, "random_lr", met))
                        add(f"{NAMES[m]}: random (lr 3e-4) - random (lr 1e-3)", P, st, k, reps[(P, st, m, "random_lr")], reps[(P, st, m, "random")],
                            val(P, st, m, "random_lr", met), val(P, st, m, "random", met))
                if all((P, st, m, "random_lr") in reps for m in ARCH):
                    r1 = np.mean([reps[(P, st, m, "imagenet")] for m in ARCH], 0)
                    r2 = np.mean([reps[(P, st, m, "random_lr")] for m in ARCH], 0)
                    add("mean of 3: ImageNet - random (lr 3e-4)", P, st, k, r1, r2,
                        np.mean([val(P, st, m, "imagenet", met) for m in ARCH]), np.mean([val(P, st, m, "random_lr", met) for m in ARCH]))
                # random-init large nets vs the small scratch models (is it just capacity / architecture?)
                for m in ARCH:
                    for ref in ("arch2", "msdse"):
                        if (P, st, m, "random") in reps and (P, st, ref, "random") in reps:
                            add(f"{NAMES[m]} (random) - {NAMES[ref]}", P, st, k, reps[(P, st, m, "random")], reps[(P, st, ref, "random")],
                                val(P, st, m, "random", met), val(P, st, ref, "random", met))
                # mean over the three architectures
                if all((P, st, m, i) in reps for m in ARCH for i in ("imagenet", "random")):
                    r1 = np.mean([reps[(P, st, m, "imagenet")] for m in ARCH], 0)
                    r2 = np.mean([reps[(P, st, m, "random")] for m in ARCH], 0)
                    add("mean of 3: ImageNet - random", P, st, k, r1, r2,
                        np.mean([val(P, st, m, "imagenet", met) for m in ARCH]), np.mean([val(P, st, m, "random", met) for m in ARCH]))
        # does pretraining shrink the internal -> external drop?  (internal and external resamples are independent)
        for k, met in enumerate(MET):
            for m in ARCH:
                ks = [(P, st, m, i) for st in ("internal", "external") for i in ("imagenet", "random")]
                if all(x in reps for x in ks):
                    dr_i = reps[(P, "internal", m, "imagenet")] - reps[(P, "external", m, "imagenet")]
                    dr_r = reps[(P, "internal", m, "random")] - reps[(P, "external", m, "random")]
                    pt_i = val(P, "internal", m, "imagenet", met) - val(P, "external", m, "imagenet", met)
                    pt_r = val(P, "internal", m, "random", met) - val(P, "external", m, "random", met)
                    d = dr_r[:, k] - dr_i[:, k]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    C.append(dict(contrast=f"{NAMES[m]}: drop(random) - drop(ImageNet)", protocol=P, set="internal-external",
                                  metric=met, diff=pt_r - pt_i, lo=lo, hi=hi,
                                  p_boot=min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), primary=False))
    CT = pd.DataFrame(C)
    # Holm over the primary contrasts
    prim = CT[CT.primary].sort_values("p_boot")
    m_ = len(prim)
    adj, run = {}, 0.0
    for i, (idx, r) in enumerate(prim.iterrows()):
        run = max(run, min(1.0, (m_ - i) * r["p_boot"]))
        adj[idx] = run
    CT["p_holm"] = CT.index.map(adj)
    CT.to_csv(out / "ablation_contrasts.csv", index=False)

    # ---------------------------------------------------------------- report
    def cell(P, st, m, init, met):
        r = R[(R.protocol == P) & (R.set == st) & (R.model == m) & (R.init == init) & (R.metric == met)]
        if r.empty:
            return "-"
        r = r.iloc[0]
        return f"{r['value']:.1f}" if met == "ece" else f"{r['value']:.1f} [{r['lo']:.1f}, {r['hi']:.1f}]"

    L = ["# Pretraining ablation (auto-generated by 07_pretrain_ablation.py)", "",
         "Same architecture, folds/seeds, augmentation and schedule (30 epochs, patience 8); only the initialisation "
         "differs (ImageNet weights, lr 3e-4 vs random init, lr 1e-3 -- the recipe used for every from-scratch model). "
         "Optional lr-matched control: random init trained with lr 3e-4 (P1 only).",
         f"Cluster bootstrap B={a.B}, shared resamples (paired). P1 internal = pooled out-of-fold (3,064 slices, 233 patients).", ""]
    for P in ("P1", "P2"):
        L += [f"## {P}", "", "| model | init | internal acc | internal macro-F1 | external acc | external macro-F1 | ECE int / ext |",
              "|---|---|---|---|---|---|---|"]
        for m, init in variants:
            if cell(P, "internal", m, init, "acc") == "-":
                continue
            L.append(f"| {NAMES[m]} | {INIT_LABEL[init]} | {cell(P, 'internal', m, init, 'acc')} | "
                     f"{cell(P, 'internal', m, init, 'macro_f1')} | {cell(P, 'external', m, init, 'acc')} | "
                     f"{cell(P, 'external', m, init, 'macro_f1')} | {cell(P, 'internal', m, init, 'ece')} / {cell(P, 'external', m, init, 'ece')} |")
        L.append("")
    L += ["## Contrasts (percentage points, 95% CI; p = two-sided bootstrap, Holm over the 12 primary accuracy contrasts)", "",
          "| contrast | protocol | set | metric | difference | p | p (Holm) |", "|---|---|---|---|---|---|---|"]
    for _, r in CT.iterrows():
        ph = "" if pd.isna(r["p_holm"]) else f"{r['p_holm']:.4f}"
        L.append(f"| {r['contrast']} | {r['protocol']} | {r['set']} | {r['metric']} | {r['diff']:.1f} [{r['lo']:.1f}, {r['hi']:.1f}] | "
                 f"{r['p_boot']:.4f} | {ph} |")
    TI = pd.DataFrame(info)
    L += ["", "## Training length (epochs run; 30 = budget reached)", "", "| protocol | model | init | mean epochs | runs that hit 30 |",
          "|---|---|---|---|---|"]
    for _, r in TI.iterrows():
        em = "-" if pd.isna(r["epochs_mean"]) else f"{r['epochs_mean']:.1f}"
        eh = "-" if pd.isna(r["epochs_max_hits"]) else f"{int(r['epochs_max_hits'])}"
        L.append(f"| {r['protocol']} | {NAMES[r['model']]} | {r['init']} | {em} | {eh}/{int(r['runs'])} |")
    L += ["", "p = 0.0000 means < 1/B. Bootstrap p-values are approximate; rely on the CIs."]
    (out / "ablation_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    T = [r"\begin{table}[t]\centering\caption{ImageNet vs.\ random initialisation of the same architecture (accuracy, \%, "
         r"95\% cluster-bootstrap CI). Internal: P1 pooled 5-fold CV / P2 test; external: de-duplicated BDNeuro.}\label{tab:ablation}",
         r"\footnotesize\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{llcccc}\toprule",
         r" & & \multicolumn{2}{c}{P1 (Figshare)} & \multicolumn{2}{c}{P2 (Kaggle)}\\ Model & Init & Internal & External & Internal & External\\\midrule"]
    for m in ARCH:
        for init in ("imagenet", "random"):
            T.append(f"{NAMES[m] if init == 'imagenet' else ''} & {'ImageNet' if init == 'imagenet' else 'random'} & " + " & ".join(
                cell(P, st, m, init, "acc") for P in ("P1", "P2") for st in ("internal", "external")) + r"\\")
        T.append(r"\midrule")
    for m in REF:
        T.append(f"{NAMES[m]} & random & " + " & ".join(cell(P, st, m, "random", "acc") for P in ("P1", "P2") for st in ("internal", "external")) + r"\\")
    T += [r"\bottomrule\end{tabular}\end{table}"]
    (out / "tab_ablation.tex").write_text("\n".join(T) + "\n", encoding="utf-8")

    if not a.no_figs:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.0), sharey=True)
        order = [(m, "random") for m in REF] + [(m, i) for m in ARCH for i in ("random", "imagenet")]
        x = np.arange(len(order))
        for ax, P in zip(axes, ("P1", "P2")):
            for k_, (st, col) in enumerate((("internal", "#999999"), ("external", "#0072B2"))):
                v, lo, hi = [], [], []
                for m, init in order:
                    r = R[(R.protocol == P) & (R.set == st) & (R.model == m) & (R.init == init) & (R.metric == "acc")].iloc[0]
                    v.append(r["value"]); lo.append(r["value"] - r["lo"]); hi.append(r["hi"] - r["value"])
                ax.bar(x + (k_ - 0.5) * 0.38, v, 0.38, color=col, label=f"{st} test", yerr=[lo, hi], capsize=1.5, error_kw=dict(lw=0.6))
            ax.set_xticks(x)
            ax.set_xticklabels([f"{NAMES[m]}\n({'IN' if i == 'imagenet' else 'rand'})" for m, i in order], rotation=50, ha="right", fontsize=6)
            ax.set_title(P)
            ax.set_ylim(40, 100)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Accuracy (%)")
        h, l_ = axes[0].get_legend_handles_labels()
        fig.legend(h, l_, loc="lower center", ncol=2, frameon=False, fontsize=7)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(out / "fig_ablation.pdf")
        fig.savefig(out / "fig_ablation.png", dpi=200)
        plt.close(fig)
    print("done ->", out)


if __name__ == "__main__":
    main()
