#!/usr/bin/env python3
"""
06_ext_sensitivity.py -- how much do the external (BDNeuro) results depend on the near-duplicate threshold, and how much
would they be inflated WITHOUT cross-source de-duplication?   (Step "gha" of the plan; no training.)

It NEVER writes splits.csv. Everything goes to --out.

Stages (default: all three, in order; each one can be re-run alone with --stage)
  hash     pHash + dHash of every Figshare / Kaggle / BDNeuro image (same functions and settings as 02_dedup_split.py),
           then every BDNeuro-vs-(Figshare|Kaggle) pair with Hamming distance <= 10 -> bd_neighbours.csv.
           Self-check: at the operating threshold (6, 'and') the clean set must equal the P3 == 'external' flag of 02.
  predict  every saved model (CV folds for P0/P1, seeds for P2) predicts ALL labelled BDNeuro images (also the ones that
           02 excluded) -> preds/<P>_<model>_s<seed>.csv.   Self-check against the run's own pred_ext.csv.
  stats    (a) threshold sensitivity: clean external set for thresholds 0..10 ('and' and pHash-only), accuracy / macro-F1
           (b) training-source-specific variant (P0/P1: overlap with Figshare only; P2: with Kaggle only)
           (c) contamination: per run, BDNeuro images whose near-duplicate was in THAT run's train/val data ('seen')
               vs images that overlap a source image the run did not train on ('unseen overlap') vs clean images,
               and the naive "all BDNeuro, no de-duplication" accuracy.
           Cluster bootstrap over BDNeuro near-duplicate clusters (the 'group' column), shared across runs/models.

PC (PowerShell):
    & $py 06_ext_sensitivity.py --root F:\\btumor\\data --runs_cv F:\\btumor\\runs_cv --runs F:\\btumor\\runs --out F:\\btumor\\results_ext_sens
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

TABLE16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)
NAMES = {"arch2": "Baseline-A", "arch5": "Baseline-B", "msdse": "MSD-SE", "mobilenetv3s": "MobileNetV3-S",
         "efficientnetb0": "EfficientNet-B0", "resnet18": "ResNet18"}
ORDER = list(NAMES)
OP_THR, OP_MODE = 6, "and"          # operating point used by 02 for the P3 flag
MAXT = 10


def popcount64(x):
    x = x.astype(np.uint64)
    return (TABLE16[(x & np.uint64(0xFFFF)).astype(np.intp)].astype(np.uint16)
            + TABLE16[((x >> np.uint64(16)) & np.uint64(0xFFFF)).astype(np.intp)]
            + TABLE16[((x >> np.uint64(32)) & np.uint64(0xFFFF)).astype(np.intp)]
            + TABLE16[((x >> np.uint64(48)) & np.uint64(0xFFFF)).astype(np.intp)])


def read_splits(root):
    df = pd.read_csv(Path(root) / "splits.csv", dtype={"patient": str}, low_memory=False)
    df["exact_dup_dropped"] = df["exact_dup_dropped"].astype(str).str.lower().eq("true")
    return df


# ============================================================================ stage 1: hashes + neighbours
def stage_hash(a, df, out):
    import imagehash
    from PIL import Image
    from tqdm import tqdm
    root = Path(a.root)
    f = out / "hashes.csv"
    if f.exists():
        H = pd.read_csv(f, dtype=str)
        print("reusing", f)
    else:
        ph, dh = [], []
        for p in tqdm(df["path"].tolist(), desc="hashing"):
            with Image.open(root / p) as im:                      # identical to 02_dedup_split.hash_images
                g = im.convert("L")
                ph.append(str(imagehash.phash(g)))
                dh.append(str(imagehash.dhash(g)))
        H = pd.DataFrame(dict(uid=df["uid"].astype(str), phash=ph, dhash=dh))
        H.to_csv(f, index=False)
    if "phash" in df:
        same = (H["phash"].str.zfill(16).values == df["phash"].astype(str).str.zfill(16).values)
        print(f"pHash identical to splits.csv for {same.mean() * 100:.2f}% of images")
        if same.mean() < 0.999:
            print("!! pHash differs from 02 for many images -- check the image files / imagehash version")
    ph = np.array([np.uint64(int(x, 16)) for x in H["phash"]], dtype=np.uint64)
    dh = np.array([np.uint64(int(x, 16)) for x in H["dhash"]], dtype=np.uint64)
    keep = ~df["exact_dup_dropped"].values
    ds = df["dataset"].values
    bd = np.where((ds == "bdneuro") & keep & (df["class"] != "unknown").values)[0]
    src = np.where(np.isin(ds, ["figshare", "kaggle"]) & keep)[0]
    rows = []
    for s in range(0, len(bd), 256):
        bi = bd[s:s + 256]
        dp = popcount64(np.bitwise_xor(ph[bi, None], ph[None, src]))
        ii, jj = np.nonzero(dp <= MAXT)
        if len(ii) == 0:
            continue
        gi, gj = bi[ii], src[jj]
        dd = popcount64(np.bitwise_xor(dh[gi], dh[gj]))
        rows.append(pd.DataFrame(dict(bd_uid=df["uid"].values[gi], src_uid=df["uid"].values[gj], src_dataset=ds[gj],
                                      dp=dp[ii, jj].astype(int), dd=dd.astype(int))))
    N = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["bd_uid", "src_uid", "src_dataset", "dp", "dd"])
    N.to_csv(out / "bd_neighbours.csv", index=False)
    print(f"{len(N)} BDNeuro-source pairs with pHash distance <= {MAXT}")
    # self-check against the P3 flag written by 02
    D = distances(N, df)
    lab = df[(df["dataset"] == "bdneuro") & (df["class"] != "unknown")]
    clean = (D.reindex(lab["uid"].astype(str))["and_any"].values > OP_THR)
    ext = (lab["P3"] == "external").values
    agree = (clean == ext).mean()
    msg = (f"self-check: clean set at thr {OP_THR} ('{OP_MODE}') vs P3=='external': agreement {agree * 100:.2f}% "
           f"(clean {clean.sum()}, P3 external {ext.sum()})")
    print(msg)
    (out / "selfcheck_hash.txt").write_text(msg + "\n")
    if agree < 0.999:
        print("!! the recomputed external set does NOT match 02 -- do not use the results before this is understood")


def distances(N, df):
    """Per BDNeuro uid: smallest distance to Figshare / Kaggle / any source, for 'and' (max(dp,dd)) and pHash-only."""
    bd = df.loc[(df["dataset"] == "bdneuro") & (df["class"] != "unknown"), "uid"].astype(str)
    D = pd.DataFrame(index=pd.Index(bd, name="uid"))
    N = N.copy()
    N["and"] = np.maximum(N["dp"], N["dd"])
    for mode, col in (("and", "and"), ("p", "dp")):
        for name, sel in (("figshare", N["src_dataset"] == "figshare"), ("kaggle", N["src_dataset"] == "kaggle"),
                          ("any", np.ones(len(N), bool))):
            m = N[sel].groupby("bd_uid")[col].min()
            D[f"{mode}_{name}"] = m.reindex(D.index).fillna(99).astype(int).values
    return D


# ============================================================================ stage 2: predictions on all of BDNeuro
def run_list(a):
    L = []
    for P in a.cv_protocols:
        for m in a.models:
            for s in a.cv_seeds:
                L.append((P, m, s, Path(a.runs_cv) / P / m / f"s{s}"))
    if a.runs:
        for m in a.models:
            for s in a.seeds:
                L.append(("P2", m, s, Path(a.runs) / "P2" / m / f"s{s}"))
    return L


def stage_predict(a, df, out):
    import torch
    import btcommon as B
    dev = a.device or B.pick_device()
    pdir = out / "preds"
    pdir.mkdir(exist_ok=True)
    checks = []
    bdall = df[(df["dataset"] == "bdneuro") & ~df["exact_dup_dropped"] & (df["class"] != "unknown")]
    for P, m, s, rdir in run_list(a):
        f = pdir / f"{P}_{m}_s{s}.csv"
        if not (rdir / "model.pt").exists():
            print(f"[missing] {rdir / 'model.pt'}")
            continue
        if not f.exists():
            ck = torch.load(rdir / "model.pt", map_location="cpu")
            classes = ck["classes"]
            model = B.build_model(ck["model"], len(classes), ck["img"], pretrained=False)
            model.load_state_dict(ck["state_dict"])
            model = model.to(dev).eval()
            rows = bdall[bdall["class"].isin(classes)]
            X = B.load_subset(a.root, df, rows, ck["img"])
            pr = []
            with torch.no_grad():
                for i in range(0, len(X), 64):
                    xb = B.prep(torch.from_numpy(np.ascontiguousarray(X[i:i + 64])).to(dev), dev, train=False)
                    pr.append(torch.softmax(model(xb), 1).float().cpu())
            pr = torch.cat(pr).numpy()
            p = pd.DataFrame(pr, columns=[f"p_{c}" for c in classes])
            p.insert(0, "y_pred", [classes[i] for i in pr.argmax(1)])
            p.insert(0, "y_true", rows["class"].values)
            p.insert(0, "uid", rows["uid"].values)
            p.to_csv(f, index=False)
            del model
            if dev == "xpu":
                torch.xpu.empty_cache()
            print(f"predicted {P}/{m}/s{s}: n={len(p)}  acc(all BDNeuro)={np.mean(p.y_true == p.y_pred) * 100:.1f}%")
        p = pd.read_csv(f)
        old = rdir / "pred_ext.csv"
        if old.exists():
            o = pd.read_csv(old).set_index("uid")
            q = p.set_index("uid").reindex(o.index)
            pc = [c for c in o.columns if c.startswith("p_")]
            checks.append(dict(protocol=P, model=m, seed=s, n_ext=len(o), missing=int(q["y_pred"].isna().sum()),
                               pred_agree=float((q["y_pred"] == o["y_pred"]).mean()),
                               max_abs_prob_diff=float(np.nanmax(np.abs(q[pc].values - o[pc].values)))))
    C = pd.DataFrame(checks)
    C.to_csv(out / "selfcheck_predictions.csv", index=False)
    if len(C):
        print(f"self-check vs pred_ext.csv: min agreement {C.pred_agree.min() * 100:.2f}%, "
              f"max |prob diff| {C.max_abs_prob_diff.max():.2e}, missing {C.missing.sum()}")


# ============================================================================ stage 3: statistics
def conf_stats(y, p, cl, K, C):
    """per-cluster confusion counts -> [C, K*K]"""
    return np.bincount(cl * K * K + y * K + p, minlength=C * K * K).reshape(C, K * K).astype(float)


def metrics_from_conf(cm, K):
    """cm [..., K*K] -> acc, macro-F1, balanced accuracy (all [...])"""
    cm = cm.reshape(cm.shape[:-1] + (K, K))
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    rows, cols, n = cm.sum(-1), cm.sum(-2), cm.sum((-1, -2))
    acc = tp.sum(-1) / np.maximum(n, 1)
    prec = tp / np.maximum(cols, 1e-12)
    rec = tp / np.maximum(rows, 1e-12)
    f1 = np.where(rows + cols > 0, 2 * tp / np.maximum(rows + cols, 1e-12), np.nan)
    present = rows > 0
    mf1 = np.nansum(np.where(present, f1, 0), -1) / np.maximum(present.sum(-1), 1)
    bacc = np.nansum(np.where(present, rec, 0), -1) / np.maximum(present.sum(-1), 1)
    return acc, mf1, bacc


def stage_stats(a, df, out):
    rng = np.random.default_rng(0)
    N = pd.read_csv(out / "bd_neighbours.csv")
    D = distances(N, df)
    N["and"] = np.maximum(N["dp"], N["dd"])
    lab = df[(df["dataset"] == "bdneuro") & (df["class"] != "unknown")].copy()
    lab.index = lab["uid"].astype(str)
    clusters = pd.factorize(lab["group"].astype(str))[0]
    cl_of = dict(zip(lab.index, clusters))
    Ccount = int(clusters.max()) + 1
    W = rng.multinomial(Ccount, np.full(Ccount, 1 / Ccount), size=a.B).astype(float)

    preds = {}
    for P, m, s, rdir in run_list(a):
        f = out / "preds" / f"{P}_{m}_s{s}.csv"
        if f.exists():
            preds[(P, m, s)] = pd.read_csv(f).set_index("uid")
    if not preds:
        sys.exit("no predictions found -- run --stage predict first")

    def evaluate(P, m, masks):
        """masks: dict seed -> boolean Series over uid (which BDNeuro images to use for that run).
        Returns point estimates (mean over runs) and bootstrap replicates of acc / macro-F1 / balanced acc."""
        pt, rep = [], []
        for s, msk in masks.items():
            p = preds[(P, m, s)]
            q = p[msk.reindex(p.index).fillna(False).values]
            if len(q) == 0:
                continue
            classes = [c[2:] for c in p.columns if c.startswith("p_")]
            K = len(classes)
            ci_ = {c: i for i, c in enumerate(classes)}
            y = q["y_true"].map(ci_).values
            yp = q["y_pred"].map(ci_).values
            cl = np.array([cl_of[u] for u in q.index])
            S = conf_stats(y, yp, cl, K, Ccount)
            pt.append(np.array(metrics_from_conf(S.sum(0), K)) * 100)
            rep.append(np.stack(metrics_from_conf(W @ S, K), -1) * 100)
            n = len(q)
        if not pt:
            return None
        return dict(pt=np.mean(pt, 0), rep=np.mean(rep, 0), n=n, runs=len(pt))

    def units(P):
        return a.cv_seeds if P in a.cv_protocols else a.seeds

    protos = [p for p in a.cv_protocols] + (["P2"] if a.runs else [])
    rows, reps = [], {}

    # ---- (a)+(b) threshold sensitivity --------------------------------------------------------------
    variants = [("and", "any"), ("p", "any"), ("and", "source")]
    for mode, src in variants:
        for t in a.thr_list:
            for P in protos:
                col = f"{mode}_{'any' if src == 'any' else ('kaggle' if P == 'P2' else 'figshare')}"
                clean = D[col] > t
                for m in a.models:
                    if not all((P, m, s) in preds for s in units(P)):
                        continue
                    r = evaluate(P, m, {s: clean for s in units(P)})
                    if r is None:
                        continue
                    reps[("thr", mode, src, t, P, m)] = r["rep"]
                    for k, met in enumerate(("acc", "macro_f1", "bal_acc")):
                        lo, hi = np.percentile(r["rep"][:, k], [2.5, 97.5])
                        rows.append(dict(analysis="threshold", mode=mode, source=src, thr=t, protocol=P, model=m,
                                         n=r["n"], runs=r["runs"], metric=met, value=r["pt"][k], lo=lo, hi=hi))
    T = pd.DataFrame(rows)

    # ---- (c) contamination by what each run actually trained on --------------------------------------
    near = N[N["and"] <= OP_THR]
    crow = []
    for P in protos:
        for m in a.models:
            if not all((P, m, s) in preds for s in units(P)):
                continue
            cats = {"clean": {}, "overlap_unseen": {}, "overlap_seen": {}, "all": {}}
            for s in units(P):
                col = f"{P}_s{s}"
                if col not in df:
                    continue
                tr = set(df.loc[df[col].isin(["train", "val"]), "uid"].astype(str))
                seen = set(near.loc[near["src_uid"].astype(str).isin(tr), "bd_uid"].astype(str))
                is_clean = D["and_any"] > OP_THR
                is_seen = pd.Series(D.index.isin(list(seen)), index=D.index)
                cats["clean"][s] = is_clean
                cats["overlap_seen"][s] = ~is_clean & is_seen
                cats["overlap_unseen"][s] = ~is_clean & ~is_seen
                cats["all"][s] = pd.Series(True, index=D.index)
            res = {k: evaluate(P, m, v) for k, v in cats.items()}
            for k, r in res.items():
                if r is None:
                    continue
                for j, met in enumerate(("acc", "macro_f1", "bal_acc")):
                    lo, hi = np.percentile(r["rep"][:, j], [2.5, 97.5])
                    crow.append(dict(protocol=P, model=m, subset=k, n=r["n"], metric=met, value=r["pt"][j], lo=lo, hi=hi))
                if k == "overlap_seen" and res.get("overlap_unseen") is not None:
                    for j, met in enumerate(("acc", "macro_f1", "bal_acc")):
                        dlt = r["rep"][:, j] - res["overlap_unseen"]["rep"][:, j]
                        lo, hi = np.percentile(dlt, [2.5, 97.5])
                        crow.append(dict(protocol=P, model=m, subset="overlap_seen - overlap_unseen", n=np.nan, metric=met,
                                         value=r["pt"][j] - res["overlap_unseen"]["pt"][j], lo=lo, hi=hi))
                if k != "clean" and res["clean"] is not None:
                    for j, met in enumerate(("acc", "macro_f1", "bal_acc")):
                        dlt = r["rep"][:, j] - res["clean"]["rep"][:, j]
                        lo, hi = np.percentile(dlt, [2.5, 97.5])
                        crow.append(dict(protocol=P, model=m, subset=f"{k} - clean", n=np.nan, metric=met,
                                         value=r["pt"][j] - res["clean"]["pt"][j], lo=lo, hi=hi))
    CT = pd.DataFrame(crow)
    T.to_csv(out / "ext_threshold.csv", index=False)
    CT.to_csv(out / "ext_contamination.csv", index=False)

    # ---- counts ----------------------------------------------------------------------------------------
    cnt = []
    for mode in ("and", "p"):
        for t in a.thr_list:
            cl3 = D.index.isin(lab.index[lab["class"] != "notumor"])
            cnt.append(dict(mode=mode, thr=t, clean_4class=int((D[f"{mode}_any"] > t).sum()),
                            clean_3class=int(((D[f"{mode}_any"] > t) & cl3).sum()),
                            overlap_figshare=int((D[f"{mode}_figshare"] <= t).sum()),
                            overlap_kaggle=int((D[f"{mode}_kaggle"] <= t).sum())))
    CN = pd.DataFrame(cnt)
    CN.to_csv(out / "ext_counts.csv", index=False)
    write_report(a, out, T, CT, CN, len(D))
    if not a.no_figs:
        figures(a, out, T, CT)


def fmt(r):
    return f"{r['value']:.1f} [{r['lo']:.1f}, {r['hi']:.1f}]"


def write_report(a, out, T, CT, CN, n_bd):
    L = ["# External-set sensitivity (auto-generated by 06_ext_sensitivity.py)", "",
         f"BDNeuro labelled images: {n_bd}. Operating point of the paper: threshold {OP_THR}, mode '{OP_MODE}' "
         "(pHash AND dHash within the threshold), overlap with Figshare OR Kaggle. P0/P1 = pooled 5 CV folds "
         f"(mean over folds), P2 = mean over seeds. 95% CI: cluster bootstrap over BDNeuro near-duplicate clusters (B={a.B}).", "",
         "## Size of the clean external set", "",
         "| mode | threshold | clean (4 classes, P2) | clean (3 classes, P0/P1) | overlap Figshare | overlap Kaggle |",
         "|---|---|---|---|---|---|"]
    for _, r in CN.iterrows():
        L.append(f"| {r['mode']} | {r['thr']} | {r['clean_4class']} | {r['clean_3class']} | {r['overlap_figshare']} | {r['overlap_kaggle']} |")
    L.append("")
    for metric in ("acc", "macro_f1"):
        L += [f"## External {metric} vs threshold ('and', any source)", ""]
        for P in sorted(T["protocol"].unique()):
            q = T[(T.metric == metric) & (T["mode"] == "and") & (T.source == "any") & (T.protocol == P)]
            ths = sorted(q.thr.unique())
            L += [f"### {P}", "", "| model | " + " | ".join(f"thr {t}" for t in ths) + " | max - min |",
                  "|---|" + "---|" * (len(ths) + 1)]
            for m in ORDER:
                qq = q[q.model == m].set_index("thr")
                if qq.empty:
                    continue
                L.append(f"| {NAMES[m]} | " + " | ".join(fmt(qq.loc[t]) for t in ths) +
                         f" | {qq['value'].max() - qq['value'].min():.1f} |")
            L.append("")
    L += ["## Variants at the operating threshold (accuracy)", "",
          "| protocol | model | and/any (paper) | pHash only/any | and/training source only |", "|---|---|---|---|---|"]
    for P in sorted(T["protocol"].unique()):
        for m in ORDER:
            cells = []
            for mode, src in (("and", "any"), ("p", "any"), ("and", "source")):
                q = T[(T.metric == "acc") & (T["mode"] == mode) & (T.source == src) & (T.protocol == P) & (T.model == m) & (T.thr == OP_THR)]
                cells.append(fmt(q.iloc[0]) if len(q) else "-")
            if any(c != "-" for c in cells):
                L.append(f"| {P} | {NAMES[m]} | " + " | ".join(cells) + " |")
    L += ["", "## Contamination: what if BDNeuro were used without de-duplication? (accuracy)", "",
          "overlap_seen = a near-duplicate (thr 6, 'and') of the image was in this run's own train/val data; "
          "overlap_unseen = it overlaps a Figshare/Kaggle image that this run did not train on; all = whole BDNeuro (naive).", "",
          "| protocol | model | clean | overlap unseen | overlap seen | all (naive) | all - clean | unseen - clean (source shift) | seen - unseen (memorisation) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for P in sorted(CT["protocol"].unique()):
        for m in ORDER:
            q = CT[(CT.protocol == P) & (CT.model == m) & (CT.metric == "acc")].set_index("subset")
            if q.empty:
                continue
            g = lambda k: (fmt(q.loc[k]) + (f" (n={int(q.loc[k, 'n'])})" if k in ("clean", "overlap_seen", "overlap_unseen") and not np.isnan(q.loc[k, 'n']) else "")) if k in q.index else "-"
            L.append(f"| {P} | {NAMES[m]} | {g('clean')} | {g('overlap_unseen')} | {g('overlap_seen')} | {g('all')} | "
                     f"{g('all - clean')} | {g('overlap_unseen - clean')} | {g('overlap_seen - overlap_unseen')} |")
    L += ["", "n for P0/P1 'seen'/'unseen' is from the last fold (it differs slightly between folds).", "",
          "Balanced accuracy and macro-F1 for every subset are in ext_contamination.csv (class mix differs between subsets)."]
    (out / "ext_sensitivity.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    # LaTeX: accuracy vs threshold for the primary protocols
    tex = [r"\begin{table}[t]\centering\caption{External (BDNeuro) accuracy (\%) when the de-duplication threshold "
           r"changes (pHash and dHash, Hamming bits). Operating point: 6.}\label{tab:extsens}", r"\footnotesize\setlength{\tabcolsep}{3pt}"]
    q = T[(T.metric == "acc") & (T["mode"] == "and") & (T.source == "any")]
    ths = sorted(q.thr.unique())
    tex += [r"\begin{tabular}{ll" + "c" * len(ths) + r"}\toprule", "Prot. & Model & " + " & ".join(str(t) for t in ths) + r"\\\midrule"]
    for P in sorted(q.protocol.unique()):
        for m in ORDER:
            qq = q[(q.protocol == P) & (q.model == m)].set_index("thr")
            if qq.empty:
                continue
            tex.append(f"{P} & {NAMES[m]} & " + " & ".join(f"{qq.loc[t, 'value']:.1f}" for t in ths) + r"\\")
        tex.append(r"\midrule")
    tex[-1] = r"\bottomrule\end{tabular}\end{table}"
    (out / "tab_ext_sensitivity.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def figures(a, out, T, CT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = dict(arch2="#999999", arch5="#555555", msdse="#E69F00", mobilenetv3s="#56B4E9", efficientnetb0="#0072B2",
                resnet18="#009E73")
    protos = sorted(T["protocol"].unique())
    fig, axes = plt.subplots(1, len(protos), figsize=(3.4 * len(protos), 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, P in zip(axes, protos):
        q = T[(T.metric == "acc") & (T["mode"] == "and") & (T.source == "any") & (T.protocol == P)]
        for m in ORDER:
            qq = q[q.model == m].sort_values("thr")
            if qq.empty:
                continue
            ax.plot(qq.thr, qq.value, "-o", ms=3, color=cols[m], label=NAMES[m])
            ax.fill_between(qq.thr, qq.lo, qq.hi, color=cols[m], alpha=0.12, lw=0)
        ax.axvline(OP_THR, ls=":", color="k", lw=0.8)
        ax.set_title(P)
        ax.set_xlabel("near-duplicate threshold (bits)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("External accuracy (%)")
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="lower center", ncol=6, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out / "fig_ext_threshold.pdf")
    fig.savefig(out / "fig_ext_threshold.png", dpi=200)
    plt.close(fig)

    subs = [("clean", "clean (de-duplicated)", "#0072B2"), ("overlap_unseen", "overlap, not trained on", "#BBBBBB"),
            ("overlap_seen", "overlap, near-duplicate trained on", "#D55E00"), ("all", "all BDNeuro (naive)", "#444444")]
    protos = sorted(CT["protocol"].unique())
    fig, axes = plt.subplots(1, len(protos), figsize=(3.4 * len(protos), 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(ORDER))
    w = 0.2
    for ax, P in zip(axes, protos):
        for k_, (sub, lab, col) in enumerate(subs):
            q = CT[(CT.protocol == P) & (CT.metric == "acc") & (CT.subset == sub)].set_index("model").reindex(ORDER)
            ax.bar(x + (k_ - 1.5) * w, q["value"], w, color=col, label=lab,
                   yerr=[q["value"] - q["lo"], q["hi"] - q["value"]], capsize=1.2, error_kw=dict(lw=0.6))
        ax.set_title(P)
        ax.set_xticks(x)
        ax.set_xticklabels([NAMES[m] for m in ORDER], rotation=35, ha="right", fontsize=7)
        ax.set_ylim(0, 102)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("BDNeuro accuracy (%)")
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="lower center", ncol=4, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(out / "fig_ext_contamination.pdf")
    fig.savefig(out / "fig_ext_contamination.png", dpi=200)
    plt.close(fig)


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="data root (contains splits.csv and the images)")
    ap.add_argument("--runs_cv", required=True, help="CV runs for P0/P1 (folds stored as seeds 10..14)")
    ap.add_argument("--runs", default=None, help="seed runs that contain P2 (omit to skip P2)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cv_protocols", nargs="+", default=["P0", "P1"])
    ap.add_argument("--cv_seeds", nargs="+", type=int, default=[10, 11, 12, 13, 14])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--models", nargs="+", default=ORDER, choices=ORDER)
    ap.add_argument("--thr_list", nargs="+", type=int, default=[0, 2, 4, 6, 8, 10])
    ap.add_argument("--stage", choices=["all", "hash", "predict", "stats"], default="all")
    ap.add_argument("--device", default=None)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--no_figs", action="store_true")
    a = ap.parse_args()
    assert max(a.thr_list) <= MAXT
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = read_splits(a.root)
    json.dump(vars(a), open(out / "args.json", "w"), indent=1)
    if a.stage in ("all", "hash"):
        stage_hash(a, df, out)
    if a.stage in ("all", "predict"):
        stage_predict(a, df, out)
    if a.stage in ("all", "stats"):
        stage_stats(a, df, out)
    print("done ->", out)


if __name__ == "__main__":
    main()
