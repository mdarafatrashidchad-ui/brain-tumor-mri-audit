#!/usr/bin/env python3
"""
05_stats.py -- statistics, tables and figures from the saved predictions of 03_train_eval.py.

    & $py -m pip install --no-cache-dir matplotlib          (once)
    & $py 05_stats.py --runs F:\\btumor\\runs --out F:\\btumor\\results      (reads F:\\btumor\\data\\splits.csv for the clusters)

Reads  RUNS/<P>/<model>/s<seed>/pred_test.csv, pred_ext.csv  and RUNS/summary.csv
Writes OUT/ :
  metrics_ci.csv         acc / macro-F1 / ECE per protocol x model x set: seed-mean, seed-SD, 95% bootstrap CI
  leakage_gap.csv        N1: P0 (random slice split) minus P1 (patient-grouped) per model + overall, with 95% CI
  external_drop.csv      N2: internal-test minus external (BDNeuro) accuracy per protocol x model, with 95% CI
  external_per_class.csv per-class recall on the external set
  confusion_pooled.csv   confusion counts pooled over seeds/folds
  mcnemar.csv / mcnemar_summary.csv   paired tests on identical test images (image-level McNemar + cluster-level sign-flip), Holm-corrected
  selective.csv          selective prediction: accuracy at fixed coverage, AURC, coverage at >=99 % accuracy
  tab_main.tex, tab_leakage.tex, tab_efficiency.tex   LaTeX (booktabs)
  fig_leakage / fig_external / fig_riskcov / fig_params  (.pdf and .png)
  results_summary.md     all key numbers in one readable file

Cluster bootstrap: B resamples of whole CLUSTERS of test images (patients for Figshare, near-duplicate groups for
Kaggle/BDNeuro; slices of one patient are not independent). Independent per seed for the internal test sets, the SAME
resample for all seeds on the external set (same image set); the statistic is the mean over the 3 training seeds.  The CI therefore reflects test-set sampling uncertainty; training-seed variability is reported
separately as the seed SD.
"""
import argparse, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

MODELS = ["arch2", "arch5", "msdse", "mobilenetv3s", "efficientnetb0", "resnet18"]
# labels used in tables/figures -- change here if you rename the models
DISPLAY = {"arch2": "Baseline-A", "arch5": "Baseline-B", "msdse": "MSD-SE",
           "mobilenetv3s": "MobileNetV3-S", "efficientnetb0": "EfficientNet-B0", "resnet18": "ResNet18"}
COLORS = {"arch2": "#0072B2", "arch5": "#56B4E9", "msdse": "#D55E00",
          "mobilenetv3s": "#009E73", "efficientnetb0": "#E69F00", "resnet18": "#CC79A7"}
PROTOS = ["P0", "P1", "P2"]
SEEDS = [0, 1, 2]
FOLDS = [10, 11, 12, 13, 14]       # 5-fold CV of the Figshare protocols (seed ids written by 02b_cv_splits.py)
CV = False                          # True when --runs_cv is given: P0/P1 come from the CV runs
W_CACHE = {}


def units(P, st):
    """Keys that play the role of 'seed' for protocol P and set st.  In CV mode the internal test set of P0/P1 is ONE pooled
    out-of-fold set (key 'cv'); the external set is evaluated once per fold (same images for every fold)."""
    if CV and P in ("P0", "P1"):
        return ["cv"] if st == "test" else FOLDS
    return SEEDS
SETS = ["test", "ext"]
COVS = [1.0, 0.9, 0.8, 0.7, 0.5]


# ----------------------------------------------------------------------------- loading / metrics
def load_runs(runs, gmap, runs_cv=None):
    """gmap: uid -> cluster id (patient for Figshare, near-duplicate cluster for Kaggle/BDNeuro)."""
    R = {}
    combos = []
    for P in PROTOS:
        cvp = runs_cv is not None and P in ("P0", "P1")
        for m, s, st in itertools.product(MODELS, FOLDS if cvp else SEEDS, SETS):
            combos.append((P, m, s, st, (runs_cv if cvp else runs)))
    for P, m, s, st, base in combos:
        f = base / P / m / f"s{s}" / f"pred_{st}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f).sort_values("uid").reset_index(drop=True)
        classes = [c[2:] for c in d.columns if c.startswith("p_")]
        cmap = {c: i for i, c in enumerate(classes)}
        prob = d[[f"p_{c}" for c in classes]].to_numpy(float)
        miss = [u for u in d["uid"] if u not in gmap]
        if miss:
            raise SystemExit(f"{len(miss)} uids of {f} are not in splits.csv (e.g. {miss[0]}) -- wrong --splits file?")
        cl = pd.factorize(d["uid"].map(gmap))[0]
        R[(P, m, s, st)] = dict(uid=d["uid"].to_numpy(), cl=cl, y=d["y_true"].map(cmap).to_numpy(),
                                pred=d["y_pred"].map(cmap).to_numpy(), prob=prob, classes=classes,
                                conf=prob.max(1))
    if runs_cv is not None:                       # pool the 5 test folds into one out-of-fold set per protocol x model
        for P in ("P0", "P1"):
            for m in MODELS:
                parts = [R[(P, m, f, "test")] for f in FOLDS if (P, m, f, "test") in R]
                if not parts:
                    continue
                uid = np.concatenate([p["uid"] for p in parts])
                if len(set(uid)) != len(uid):
                    raise SystemExit(f"{P}/{m}: a slice is in more than one test fold")
                o = np.argsort(uid)
                cat = lambda k: np.concatenate([p[k] for p in parts])[o]
                grp = np.array([gmap[u] for u in uid[o]])
                R[(P, m, "cv", "test")] = dict(uid=uid[o], cl=np.unique(grp, return_inverse=True)[1], y=cat("y"), pred=cat("pred"),
                                               prob=np.concatenate([p["prob"] for p in parts])[o], classes=parts[0]["classes"], conf=cat("conf"))
        n0 = {len(R[k]["y"]) for k in R if k[2] == "cv"}
        print(f"CV mode: pooled out-of-fold test sets of {sorted(n0)} slices (P0/P1)")
    return R


def acc_f(y, p):
    return float((y == p).mean())


def f1_f(y, p, k):
    f = []
    for c in range(k):
        tp = ((y == c) & (p == c)).sum(); fp = ((y != c) & (p == c)).sum(); fn = ((y == c) & (p != c)).sum()
        den = 2 * tp + fp + fn
        f.append(2 * tp / den if den else 0.0)
    return float(np.mean(f))


def ece_f(conf, correct, bins=15):
    b = np.clip(np.ceil(conf * bins).astype(int) - 1, 0, bins - 1)
    e = 0.0
    for i in range(bins):
        m = b == i
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def point(r):
    k = len(r["classes"])
    return dict(acc=acc_f(r["y"], r["pred"]), f1=f1_f(r["y"], r["pred"], k),
                ece=ece_f(r["conf"], (r["y"] == r["pred"]).astype(float)))


def cluster_stats(r, bins=15):
    """Per-cluster sufficient statistics, so that a cluster bootstrap is a matrix product."""
    cl, y, p, conf = r["cl"], r["y"], r["pred"], r["conf"]
    C, k = int(cl.max()) + 1, len(r["classes"])
    corr = (y == p).astype(float)
    tp, fp, fn = np.zeros((C, k)), np.zeros((C, k)), np.zeros((C, k))
    np.add.at(tp, (cl, y), corr)
    wrong = (y != p)
    np.add.at(fp, (cl[wrong], p[wrong]), 1.0)
    np.add.at(fn, (cl[wrong], y[wrong]), 1.0)
    bi = np.clip(np.ceil(conf * bins).astype(int) - 1, 0, bins - 1)
    sc, sf = np.zeros((C, bins)), np.zeros((C, bins))
    np.add.at(sc, (cl, bi), corr)
    np.add.at(sf, (cl, bi), conf)
    return dict(C=C, n=np.bincount(cl, minlength=C).astype(float), corr=np.bincount(cl, corr, C),
                tp=tp, fp=fp, fn=fn, sc=sc, sf=sf)


def boot_run(S, W):
    """metrics for cluster-bootstrap weights W (B x C: how often each cluster is drawn) -> dict of arrays (B,)"""
    n = W @ S["n"]
    TP, FP, FN = W @ S["tp"], W @ S["fp"], W @ S["fn"]
    den = 2 * TP + FP + FN
    f1 = np.where(den > 0, 2 * TP / np.maximum(den, 1), 0.0).mean(1)
    return {"acc": (W @ S["corr"]) / n, "f1": f1, "ece": np.abs(W @ S["sc"] - W @ S["sf"]).sum(1) / n}


def draw_w(C, B, rng):
    return rng.multinomial(C, np.full(C, 1.0 / C), size=B).astype(float)


def boot_group(R, P, m, st, B, rng):
    """cluster-bootstrap replicates (B,) of the seed-mean metric for one protocol x model x set.
    Whole clusters (patients / near-duplicate groups) are resampled; independently per seed for the internal test
    sets (different images), with the same resample for all seeds on the external set (same images)."""
    seeds = [s for s in units(P, st) if (P, m, s, st) in R]
    Wshared = None
    acc = {"acc": [], "f1": [], "ece": []}
    for s in seeds:
        r = R[(P, m, s, st)]
        S = cluster_stats(r)
        if s == "cv":                      # same patients in P0 and P1 -> the same resample (paired gap), cached
            key = ("cv", S["C"])
            if key not in W_CACHE:
                W_CACHE[key] = draw_w(S["C"], B, rng)
            W = W_CACHE[key]
        elif st == "ext":
            if Wshared is None:
                Wshared = draw_w(S["C"], B, rng)
            W = Wshared
        else:
            W = draw_w(S["C"], B, rng)
        o = boot_run(S, W)
        for k_ in acc:
            acc[k_].append(o[k_])
    return {k_: np.mean(v, 0) for k_, v in acc.items()}


def ci(a, lo=2.5, hi=97.5):
    return float(np.percentile(a, lo)), float(np.percentile(a, hi))


# ----------------------------------------------------------------------------- analyses
def metrics_table(R, summ, B, rng, store):
    rows = []
    for P, m, st in itertools.product(PROTOS, MODELS, SETS):
        seeds = [s for s in units(P, st) if (P, m, s, st) in R]
        if not seeds:
            continue
        bg = boot_group(R, P, m, st, B, rng)
        store[(P, m, st)] = bg
        if seeds == ["cv"]:                # pooled out-of-fold estimate; SD over the 5 folds
            folds = [f for f in FOLDS if (P, m, f, "test") in R]
            pts_f = pd.DataFrame([point(R[(P, m, f, "test")]) for f in folds])
            pt, sd_ = point(R[(P, m, "cv", "test")]), pts_f.std(ddof=1)
            r0 = R[(P, m, "cv", "test")]
            main_ = {k_: pt[k_] for k_ in ("acc", "f1", "ece")}
            n_, ncl_, nu_ = len(r0["y"]), int(r0["cl"].max() + 1), len(folds)
        else:
            pts = pd.DataFrame([point(R[(P, m, s, st)]) for s in seeds])
            sd_ = pts.std(ddof=1) if len(seeds) > 1 else pd.Series({k_: np.nan for k_ in ("acc", "f1", "ece")})
            main_ = {k_: pts[k_].mean() for k_ in ("acc", "f1", "ece")}
            n_ = int(np.mean([len(R[(P, m, s, st)]["y"]) for s in seeds]))
            ncl_ = int(round(np.mean([R[(P, m, s, st)]["cl"].max() + 1 for s in seeds])))
            nu_ = len(seeds)
        row = dict(protocol=P, model=m, set=st, n=n_, n_clusters=ncl_, seeds=nu_)
        for k_ in ("acc", "f1", "ece"):
            lo, hi = ci(bg[k_])
            row.update({k_: main_[k_], f"{k_}_sd": sd_[k_], f"{k_}_lo": lo, f"{k_}_hi": hi})
        sm = summ[(summ.protocol == P) & (summ.model == m)]
        pre = "test_" if st == "test" else "ext_"
        row["mcc"] = sm[pre + "mcc"].mean()
        row["auc"] = sm[pre + "auc"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def leakage_table(store, mt):
    rows, per_model = [], {}
    for m in MODELS:
        a, b = store[("P0", m, "test")], store[("P1", m, "test")]
        p0 = mt[(mt.protocol == "P0") & (mt.model == m) & (mt.set == "test")].iloc[0]
        p1 = mt[(mt.protocol == "P1") & (mt.model == m) & (mt.set == "test")].iloc[0]
        per_model[m] = (a, b)
        row = dict(model=m, acc_P0=p0.acc, acc_P1=p1.acc, f1_P0=p0.f1, f1_P1=p1.f1, ece_P0=p0.ece, ece_P1=p1.ece)
        for key, name, sign in (("acc", "gap_acc", 1), ("f1", "gap_f1", 1), ("ece", "ece_increase", -1)):
            d = sign * (a[key] - b[key])
            lo, hi = ci(d)
            row.update({name: sign * (p0[key] - p1[key]), name + "_lo": lo, name + "_hi": hi})
        er = (1 - b["acc"]) / (1 - a["acc"])
        lo, hi = ci(er)
        row.update(err_ratio=(1 - p1.acc) / (1 - p0.acc), err_ratio_lo=lo, err_ratio_hi=hi)
        rows.append(row)
    # overall = mean over the six models
    row = dict(model="ALL (mean of models)")
    for c in ("acc_P0", "acc_P1", "f1_P0", "f1_P1", "ece_P0", "ece_P1"):
        row[c] = np.mean([r[c] for r in rows])
    for key, name, sign in (("acc", "gap_acc", 1), ("f1", "gap_f1", 1), ("ece", "ece_increase", -1)):
        d = np.mean([sign * (per_model[m][0][key] - per_model[m][1][key]) for m in MODELS], 0)
        lo, hi = ci(d)
        row.update({name: np.mean([r[name] for r in rows]), name + "_lo": lo, name + "_hi": hi})
    er = np.mean([(1 - per_model[m][1]["acc"]) / (1 - per_model[m][0]["acc"]) for m in MODELS], 0)
    lo, hi = ci(er)
    row.update(err_ratio=np.mean([r["err_ratio"] for r in rows]), err_ratio_lo=lo, err_ratio_hi=hi)
    rows.append(row)
    return pd.DataFrame(rows)


def external_drop(store, mt):
    rows = []
    for P, m in itertools.product(PROTOS, MODELS):
        a, b = store[(P, m, "test")], store[(P, m, "ext")]
        t = mt[(mt.protocol == P) & (mt.model == m) & (mt.set == "test")].iloc[0]
        e = mt[(mt.protocol == P) & (mt.model == m) & (mt.set == "ext")].iloc[0]
        d = a["acc"] - b["acc"]
        lo, hi = ci(d)
        rows.append(dict(protocol=P, model=m, acc_internal=t.acc, acc_external=e.acc, drop=t.acc - e.acc, drop_lo=lo, drop_hi=hi,
                         f1_internal=t.f1, f1_external=e.f1, n_external=e.n))
    return pd.DataFrame(rows)


def per_class_and_confusion(R):
    pc, cf = [], []
    for P, m in itertools.product(PROTOS, MODELS):
        for st in SETS:
            seeds = [s for s in units(P, st) if (P, m, s, st) in R]
            if not seeds:
                continue
            classes = R[(P, m, seeds[0], st)]["classes"]
            k = len(classes)
            tot = np.zeros((k, k), int)
            rec = []
            for s in seeds:
                r = R[(P, m, s, st)]
                cm = np.bincount(r["y"] * k + r["pred"], minlength=k * k).reshape(k, k)
                tot += cm
                rec.append(np.where(cm.sum(1) > 0, np.diag(cm) / np.maximum(cm.sum(1), 1), np.nan))
            rec = np.mean(rec, 0)
            if st == "ext":
                pc.append(dict(protocol=P, model=m, **{c: rec[i] for i, c in enumerate(classes)}))
            for i, ci_ in enumerate(classes):
                for j, cj in enumerate(classes):
                    cf.append(dict(protocol=P, model=m, set=st, true=ci_, pred=cj, count=int(tot[i, j])))
    return pd.DataFrame(pc), pd.DataFrame(cf)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def cluster_signflip_p(d_img, cl, rng, n_perm=10000, chunk=2000):
    """Paired randomisation test at cluster level: under H0 the sign of each cluster's summed accuracy difference
    is exchangeable. Two-sided p-value of the total difference (valid when images within a cluster are dependent)."""
    C = int(cl.max()) + 1
    d_c = np.bincount(cl, d_img.astype(float), C)
    obs = abs(d_c.sum())
    if obs == 0:
        return 1.0
    hit, done = 0, 0
    while done < n_perm:
        m = min(chunk, n_perm - done)
        sg = rng.integers(0, 2, (m, C), dtype=np.int8) * 2 - 1
        hit += int((np.abs(sg @ d_c) >= obs - 1e-9).sum())
        done += m
    return (1 + hit) / (1 + n_perm)


def mcnemar_all(R, rng):
    """Per-seed paired tests between models on identical test images.
    p_img      exact McNemar (assumes independent images -> anti-conservative for slices of the same patient)
    p_cluster  cluster-level sign-flip test (patients / near-duplicate groups kept together)  <- used for the Holm correction"""
    rows = []
    for P, st, s in [(P, st, s) for P in PROTOS for st in SETS for s in units(P, st)]:
        have = [m for m in MODELS if (P, m, s, st) in R]
        pairs = list(itertools.combinations(have, 2))
        cur = []
        for a, b in pairs:
            ra, rb = R[(P, a, s, st)], R[(P, b, s, st)]
            assert (ra["uid"] == rb["uid"]).all(), "test sets differ between models"
            ca, cb = ra["pred"] == ra["y"], rb["pred"] == rb["y"]
            a_only, b_only = int((ca & ~cb).sum()), int((~ca & cb).sum())
            nd = a_only + b_only
            p_img = binomtest(min(a_only, b_only), nd, 0.5).pvalue if nd > 0 else 1.0
            p_cl = cluster_signflip_p(ca.astype(int) - cb.astype(int), ra["cl"], rng)
            cur.append(dict(protocol=P, set=st, seed=s, a=a, b=b, acc_a=ca.mean(), acc_b=cb.mean(),
                            a_right_b_wrong=a_only, a_wrong_b_right=b_only, n_clusters=int(ra["cl"].max()) + 1,
                            p_img=p_img, p_cluster=p_cl))
        if cur:
            for key, col in (("p_img", "p_holm_img"), ("p_cluster", "p_holm")):
                ph = holm([c[key] for c in cur])
                for c, v in zip(cur, ph):
                    c[col] = v
            rows += cur
    d = pd.DataFrame(rows)
    d["better"] = np.where(d.acc_a > d.acc_b, d.a, np.where(d.acc_b > d.acc_a, d.b, "tie"))
    summ = []
    for (P, st, a, b), g in d.groupby(["protocol", "set", "a", "b"]):
        sig = g[g.p_holm < 0.05]
        sig_img = g[g.p_holm_img < 0.05]
        dirs = set(sig.better)
        summ.append(dict(protocol=P, set=st, a=a, b=b, seeds_significant=len(sig), seeds_significant_imagelevel=len(sig_img), seeds=len(g),
                         consistent_direction=(len(dirs) <= 1), better_when_significant=(list(dirs)[0] if len(dirs) == 1 else ""),
                         mean_acc_a=g.acc_a.mean(), mean_acc_b=g.acc_b.mean(), max_p_holm=g.p_holm.max()))
    return d, pd.DataFrame(summ)


def selective(R):
    grid = np.linspace(0.05, 1.0, 20)
    rows, curves = [], {}
    for P, m, st in itertools.product(PROTOS, MODELS, SETS):
        seeds = [s for s in units(P, st) if (P, m, s, st) in R]
        if not seeds:
            continue
        per, cv = [], []
        for s in seeds:
            r = R[(P, m, s, st)]
            n = len(r["y"])
            order = np.argsort(-r["conf"], kind="stable")
            err = (r["pred"] != r["y"])[order].astype(float)
            cum = np.cumsum(err) / np.arange(1, n + 1)           # risk at each coverage
            d = {f"acc@{int(c*100)}": 1 - cum[int(np.ceil(c * n)) - 1] for c in COVS}
            d["aurc"] = cum.mean()
            ok = np.where((1 - cum >= 0.99) & (np.arange(1, n + 1) >= 20))[0]
            d["cov@99"] = (ok.max() + 1) / n if len(ok) else 0.0
            per.append(d)
            cv.append([1 - cum[int(np.ceil(c * n)) - 1] for c in grid])
        rows.append(dict(protocol=P, model=m, set=st, **pd.DataFrame(per).mean().to_dict()))
        curves[(P, m, st)] = (grid, np.mean(cv, 0))
    return pd.DataFrame(rows), curves


# ----------------------------------------------------------------------------- output helpers
def pm(x, sd, d=1):
    return f"{100*x:.{d}f}" + (f" $\\pm$ {100*sd:.{d}f}" if sd == sd else "")


def fmt_ci(x, lo, hi, d=1, scale=100):
    return f"{scale*x:.{d}f} [{scale*lo:.{d}f}, {scale*hi:.{d}f}]"


def write_tex(mt, lk, summ, out):
    g = lambda P, m, st: mt[(mt.protocol == P) & (mt.model == m) & (mt.set == st)].iloc[0]
    L = ["\\begin{tabular}{lrrcccc}", "\\toprule",
         "Model & Params (M) & GFLOPs & P0 & P1 & P2 & P2$\\to$BDNeuro \\\\", "\\midrule"]
    for m in MODELS:
        s = summ[summ.model == m]
        L.append(" & ".join([DISPLAY[m], f"{s.params_M.mean():.2f}", f"{s.gflops.mean():.2f}",
                             pm(g('P0', m, 'test').acc, g('P0', m, 'test').acc_sd), pm(g('P1', m, 'test').acc, g('P1', m, 'test').acc_sd),
                             pm(g('P2', m, 'test').acc, g('P2', m, 'test').acc_sd), pm(g('P2', m, 'ext').acc, g('P2', m, 'ext').acc_sd)]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_main.tex").write_text("\n".join(L) + "\n")

    L = ["\\begin{tabular}{lrrrr}", "\\toprule",
         "Model & Acc. P0 & Acc. P1 & Gap (pts) [95\\% CI] & ECE P0$\\to$P1 \\\\", "\\midrule"]
    for _, r in lk.iterrows():
        name = DISPLAY.get(r.model, "Mean of models")
        L.append(" & ".join([name, f"{100*r.acc_P0:.1f}", f"{100*r.acc_P1:.1f}", fmt_ci(r.gap_acc, r.gap_acc_lo, r.gap_acc_hi),
                             f"{r.ece_P0:.3f}$\\to${r.ece_P1:.3f}"]) + " \\\\")
        if r.model == MODELS[-1]:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_leakage.tex").write_text("\n".join(L) + "\n")

    L = ["\\begin{tabular}{lrrrr}", "\\toprule", "Model & Params (M) & GFLOPs & Latency GPU (ms) & Latency CPU (ms) \\\\", "\\midrule"]
    for m in MODELS:
        s = summ[summ.model == m]
        L.append(" & ".join([DISPLAY[m], f"{s.params_M.mean():.2f}", f"{s.gflops.mean():.2f}",
                             f"{s.lat_dev_ms.mean():.1f}", f"{s.lat_cpu_ms.mean():.1f}"]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_efficiency.tex").write_text("\n".join(L) + "\n")


def figures(mt, lk, ed, curves, summ, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    names = [DISPLAY[m] for m in MODELS]
    x = np.arange(len(MODELS))

    def save(fig, n):
        fig.tight_layout()
        fig.savefig(out / f"{n}.pdf")
        fig.savefig(out / f"{n}.png", dpi=200)
        plt.close(fig)

    # 1. leakage: P0 vs P1
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    g = lambda P, m: mt[(mt.protocol == P) & (mt.model == m) & (mt.set == "test")].iloc[0]
    for k_, (P, lab, col) in enumerate((("P0", "P0: random slice split", "#999999"), ("P1", "P1: patient-grouped split", "#0072B2"))):
        v = np.array([100 * g(P, m).acc for m in MODELS])
        lo = np.array([100 * g(P, m).acc_lo for m in MODELS]); hi = np.array([100 * g(P, m).acc_hi for m in MODELS])
        ax.bar(x + (k_ - 0.5) * 0.38, v, 0.38, yerr=[v - lo, hi - v], capsize=1.5, color=col, label=lab, error_kw={"lw": 0.7})
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha="right"); ax.set_ylim(78, 100)
    ax.set_ylabel("Test accuracy (%)"); ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    save(fig, "fig_leakage")

    # 2. internal vs external
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
    for ax, P, t in zip(axs, PROTOS, ("P0 (Figshare, random)", "P1 (Figshare, patient-grouped)", "P2 (Kaggle, cluster-grouped)")):
        d = ed[ed.protocol == P].set_index("model")
        a = np.array([100 * d.loc[m, "acc_internal"] for m in MODELS]); b = np.array([100 * d.loc[m, "acc_external"] for m in MODELS])
        ax.bar(x - 0.2, a, 0.4, color="#0072B2", label="internal test")
        ax.bar(x + 0.2, b, 0.4, color="#D55E00", label="external (BDNeuro)")
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=40, ha="right"); ax.set_title(t, fontsize=8); ax.set_ylim(40, 100)
    axs[0].set_ylabel("Accuracy (%)"); axs[0].legend(frameon=False, loc="lower left")
    save(fig, "fig_external")

    # 3. risk-coverage
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True)
    for ax, (P, st, t) in zip(axs.ravel(), (("P1", "test", "P1 internal test"), ("P1", "ext", "P1 external"),
                                           ("P2", "test", "P2 internal test"), ("P2", "ext", "P2 external"))):
        for m in MODELS:
            if (P, m, st) in curves:
                gx, gy = curves[(P, m, st)]
                ax.plot(gx, 100 * gy, color=COLORS[m], lw=1.4 if m == "msdse" else 1.0, label=DISPLAY[m])
        ax.set_title(t, fontsize=8); ax.set_ylabel("Accuracy on accepted (%)")
    for ax in axs[1]:
        ax.set_xlabel("Coverage (fraction of cases answered)")
    axs[0, 0].legend(frameon=False, ncol=2, loc="lower left")
    save(fig, "fig_riskcov")

    # 4. params vs external accuracy (P2)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for m in MODELS:
        s = summ[summ.model == m]
        e = mt[(mt.protocol == "P2") & (mt.model == m) & (mt.set == "ext")].iloc[0]
        ax.scatter(s.params_M.mean(), 100 * e.acc, color=COLORS[m], s=28, zorder=3)
        ax.annotate(DISPLAY[m], (s.params_M.mean(), 100 * e.acc), textcoords="offset points", xytext=(4, 3), fontsize=6.5)
    ax.set_xscale("log"); ax.set_xlabel("Parameters (millions, log scale)"); ax.set_ylabel("P2$\\to$BDNeuro accuracy (%)")
    save(fig, "fig_params")


def md_table(df, fmt=None):
    fmt = fmt or {}
    cols = list(df.columns)
    L = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        L.append("| " + " | ".join(fmt.get(c, lambda v: f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v))(r[c]) for c in cols) + " |")
    return "\n".join(L)


def write_md(mt, lk, ed, pcl, mcs, sel, summ, out, B):
    pct = lambda v: f"{100*v:.1f}"
    L = ["# Results summary (auto-generated by 05_stats.py)", "",
         f"Cluster bootstrap: B={B} resamples of whole clusters (patients for Figshare, near-duplicate groups for Kaggle/BDNeuro), "
         "95% percentile CI (test-set sampling only). P2: mean of 3 training seeds; P0/P1 with --runs_cv: pooled out-of-fold estimate over the 5 CV folds (every Figshare patient tested once). "
         "SD = spread over the 3 training seeds (P2) or over the 5 folds (P0/P1 in CV mode, where the internal test estimate is the pooled out-of-fold value).", ""]
    t = mt.copy()
    t["model"] = t.model.map(DISPLAY)
    for st, title in (("test", "Internal test"), ("ext", "External test (BDNeuro, overlap-removed)")):
        x = t[t.set == st][["protocol", "model", "n", "n_clusters", "acc", "acc_sd", "acc_lo", "acc_hi", "f1", "f1_sd", "mcc", "auc", "ece"]]
        L += [f"## {title}: accuracy / macro-F1 (%)", md_table(x, {"acc": pct, "acc_sd": pct, "acc_lo": pct, "acc_hi": pct, "f1": pct, "f1_sd": pct,
                                                                "mcc": lambda v: f"{v:.3f}", "auc": lambda v: f"{v:.3f}", "ece": lambda v: f"{v:.3f}"}), ""]
    l = lk.copy(); l["model"] = l.model.map(lambda m: DISPLAY.get(m, m))
    L += ["## N1: leakage gap (P0 minus P1, percentage points) with 95% CI", md_table(
        l[["model", "acc_P0", "acc_P1", "gap_acc", "gap_acc_lo", "gap_acc_hi", "gap_f1", "ece_P0", "ece_P1", "err_ratio", "err_ratio_lo", "err_ratio_hi"]],
        {"acc_P0": pct, "acc_P1": pct, "gap_acc": lambda v: f"{100*v:.2f}", "gap_acc_lo": lambda v: f"{100*v:.2f}", "gap_acc_hi": lambda v: f"{100*v:.2f}",
         "gap_f1": lambda v: f"{100*v:.2f}", "ece_P0": lambda v: f"{v:.3f}", "ece_P1": lambda v: f"{v:.3f}",
         "err_ratio": lambda v: f"{v:.2f}", "err_ratio_lo": lambda v: f"{v:.2f}", "err_ratio_hi": lambda v: f"{v:.2f}"}), "",
          "err_ratio = error rate under P1 divided by error rate under P0 (how many times more errors once leakage is removed).", ""]
    e = ed.copy(); e["model"] = e.model.map(DISPLAY)
    L += ["## N2: internal -> external accuracy drop (percentage points) with 95% CI",
          md_table(e[["protocol", "model", "acc_internal", "acc_external", "drop", "drop_lo", "drop_hi", "n_external"]],
                   {"acc_internal": pct, "acc_external": pct, "drop": lambda v: f"{100*v:.2f}", "drop_lo": lambda v: f"{100*v:.2f}", "drop_hi": lambda v: f"{100*v:.2f}"}), ""]
    p = pcl.copy(); p["model"] = p.model.map(DISPLAY)
    L += ["## External per-class recall (mean over seeds)", md_table(p, {c: (lambda v: "" if v != v else f"{v:.3f}") for c in p.columns if c not in ("protocol", "model")}), ""]
    s = sel.copy(); s["model"] = s.model.map(DISPLAY)
    L += ["## Selective prediction (accuracy at fixed coverage; AURC; coverage at >=99% accuracy)",
          md_table(s, {c: (lambda v: f"{100*v:.1f}") for c in s.columns if c.startswith("acc@") or c == "cov@99"} | {"aurc": lambda v: f"{v:.4f}"}), ""]
    m = mcs.copy()
    L += ["## Paired tests (cluster-level sign-flip test, Holm-corrected within each protocol/set/seed). 'Significant' = number of units (training seeds for P2; the single pooled out-of-fold set for P0/P1 in CV mode; folds for the external set) with Holm-adjusted p < 0.05.",
          "Showing pairs involving MSD-SE and the best pretrained model per protocol; full table in mcnemar_summary.csv.", ""]
    keep = m[(m.a.isin(["msdse"]) | m.b.isin(["msdse"]))]
    keep = keep.assign(a=keep.a.map(DISPLAY), b=keep.b.map(DISPLAY))
    L += [md_table(keep[["protocol", "set", "a", "b", "mean_acc_a", "mean_acc_b", "seeds_significant", "consistent_direction", "better_when_significant"]],
                   {"mean_acc_a": pct, "mean_acc_b": pct, "better_when_significant": lambda v: DISPLAY.get(v, v)}), ""]
    (out / "results_summary.md").write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--runs_cv", default=None, help="runs folder of the 5-fold CV (P0/P1); if given, P0/P1 are taken from it")
    ap.add_argument("--splits", default=None, help="splits.csv (default: <runs>/../data/splits.csv)")
    ap.add_argument("--no_figs", action="store_true")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    sp = Path(a.splits) if a.splits else runs.parent / "data" / "splits.csv"
    if not sp.exists():
        raise SystemExit(f"splits.csv not found at {sp} -- pass --splits")
    sdf = pd.read_csv(sp, usecols=["uid", "group"])
    gmap = dict(zip(sdf["uid"].astype(str), sdf["group"].astype(str)))
    global CV
    CV = a.runs_cv is not None
    runs_cv = Path(a.runs_cv) if CV else None
    R = load_runs(runs, gmap, runs_cv)
    print(f"loaded {len(R)} prediction files")
    summ = pd.read_csv(runs / "summary.csv")
    if CV:
        summ = pd.concat([summ[summ.protocol == "P2"], pd.read_csv(runs_cv / "summary.csv")], ignore_index=True)

    store = {}
    mt = metrics_table(R, summ, a.B, rng, store); mt.to_csv(out / "metrics_ci.csv", index=False)
    lk = leakage_table(store, mt); lk.to_csv(out / "leakage_gap.csv", index=False)
    ed = external_drop(store, mt); ed.to_csv(out / "external_drop.csv", index=False)
    pcl, cf = per_class_and_confusion(R); pcl.to_csv(out / "external_per_class.csv", index=False); cf.to_csv(out / "confusion_pooled.csv", index=False)
    mc, mcs = mcnemar_all(R, rng); mc.to_csv(out / "mcnemar.csv", index=False); mcs.to_csv(out / "mcnemar_summary.csv", index=False)
    sel, curves = selective(R); sel.to_csv(out / "selective.csv", index=False)
    write_tex(mt, lk, summ, out)
    write_md(mt, lk, ed, pcl, mcs, sel, summ, out, a.B)
    if not a.no_figs:
        figures(mt, lk, ed, curves, summ, out)
    print("done ->", out)


if __name__ == "__main__":
    main()
