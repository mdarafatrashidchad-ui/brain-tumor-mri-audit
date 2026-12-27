#!/usr/bin/env python3
"""
04b_class_breakdown.py -- per-class view of the Grad-CAM / occlusion audit (no GPU, reads audit_images.csv from 04).

Question: which tumour classes can still be classified after the tumour is removed (i.e. from context)?
For every protocol x model x class (glioma / meningioma / pituitary):
  n slices, n patients, median tumour area, CAM energy-in-tumour, pointing hit rate,
  accuracy on the original image, with the tumour removed, with a size-matched control region removed,
  eff_acc = acc(control removed) - acc(tumour removed), eff_drop (effect on p(pred)),
  retained = accuracy after tumour removal among the originally correct slices.
Plus a "mean of models" row per class and class-vs-class contrasts of that mean.

Statistics: cluster bootstrap over patients (each patient has exactly one class, so every class is resampled on its own
patients). One weight matrix per class, shared by all models and protocols (paired); 95% percentile CIs.

    & $py 04b_class_breakdown.py --audit F:\\btumor\\results_cam_cv\\audit_images.csv --splits F:\\btumor\\data\\splits.csv --out F:\\btumor\\results_cam_cv\\per_class
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

NAMES = {"arch2": "Baseline-A", "arch5": "Baseline-B", "msdse": "MSD-SE", "mobilenetv3s": "MobileNetV3-S",
         "efficientnetb0": "EfficientNet-B0", "resnet18": "ResNet18", "center_prior": "Centre prior"}
ORDER = ["arch2", "arch5", "msdse", "mobilenetv3s", "efficientnetb0", "resnet18"]
CLASSES = ["glioma", "meningioma", "pituitary"]
PCT = {"energy", "point", "acc_orig", "acc_rm_t", "acc_rm_c", "eff_acc", "eff_drop", "retained", "area"}
METS = ["energy", "point", "acc_orig", "acc_rm_t", "acc_rm_c", "eff_acc", "eff_drop", "retained"]


def derive(d):
    d = d.copy()
    v = d["n_ctrl"] > 0
    d["acc_orig"] = d["corr"].where(v)
    d["acc_rm_t"] = d["rm_t_corr"].where(v)
    d["acc_rm_c"] = d["rm_c_corr"].where(v)
    d["eff_acc"] = d["acc_rm_c"] - d["acc_rm_t"]
    d["eff_drop"] = ((d["p_orig"] - d["rm_t_p"]) - (d["p_orig"] - d["rm_c_p"])).where(v)
    d["retained"] = d["rm_t_corr"].where(v & (d["corr"] == 1))
    extra = []
    for r in RADII(d):
        vd = d[f"n_ctrl_d{r}"] > 0
        d[f"acc_rmd{r}_t"] = d[f"rmd{r}_t_corr"].where(vd)
        d[f"acc_rmd{r}_c"] = d[f"rmd{r}_c_corr"].where(vd)
        d[f"eff_acc_d{r}"] = d[f"acc_rmd{r}_c"] - d[f"acc_rmd{r}_t"]
        extra += [f"acc_rmd{r}_t", f"acc_rmd{r}_c", f"eff_acc_d{r}"]
    # which class does the model fall back to after the tumour is removed? (needs the *_pred columns of the new 04)
    for tag, col, vv in [("r0", "rm_t_pred", v)] + [(f"r{r}", f"rmd{r}_t_pred", d[f"n_ctrl_d{r}"] > 0) for r in RADII(d)]:
        if col in d:
            for c in CLASSES:
                d[f"as_{c}_{tag}"] = (d[col] == c).astype(float).where(vv & d[col].notna())
                extra.append(f"as_{c}_{tag}")
    if "pred" in d:
        for c in CLASSES:
            d[f"as_{c}_orig"] = (d["pred"] == c).astype(float)
            extra.append(f"as_{c}_orig")
    return d, extra


def RADII(d):
    return sorted(int(c[len("n_ctrl_d"):]) for c in d.columns if c.startswith("n_ctrl_d"))


def ci(r):
    return np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True, help="audit_images.csv written by 04_gradcam_audit.py")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--no_figs", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    d, extra = derive(pd.read_csv(a.audit))
    METS_ALL = METS + extra
    radii = RADII(d)
    d = d[d["model"].isin(ORDER)]
    sdf = pd.read_csv(a.splits)
    gmap = dict(zip(sdf["uid"].astype(str), sdf["group" if "group" in sdf else "patient"].astype(str)))
    d["pat"] = d["uid"].astype(str).map(gmap)
    assert d["pat"].notna().all(), "uid without patient group"

    # one patient weight matrix per class, shared by every protocol / model (paired)
    W, pidx = {}, {}
    for c in CLASSES:
        pats = np.array(sorted(d.loc[d["cls"] == c, "pat"].unique()))
        pidx[c] = {p: i for i, p in enumerate(pats)}
        W[c] = rng.multinomial(len(pats), np.full(len(pats), 1 / len(pats)), size=a.B).astype(float)

    rows, reps = [], {}
    for (P, m, c), g in d.groupby(["protocol", "model", "cls"]):
        cl = g["pat"].map(pidx[c]).to_numpy()
        n_p = len(pidx[c])
        base = dict(protocol=P, model=m, cls=c, n_slices=len(g), n_patients=g["pat"].nunique(),
                    area_median=float(g["area"].median() * 100))
        for met in METS_ALL:
            ok = g[met].notna().to_numpy()
            if not ok.any():
                continue
            v = g[met].to_numpy(float)[ok]
            cc = cl[ok]
            s_c, n_c = np.bincount(cc, v, n_p), np.bincount(cc, minlength=n_p).astype(float)
            rep = (W[c] @ s_c) / np.maximum(W[c] @ n_c, 1)
            reps[(P, m, c, met)] = rep
            lo, hi = ci(rep)
            rows.append(dict(base, metric=met, mean=float(v.mean()), lo=lo, hi=hi))
    # mean over the six models (same patient resample -> valid CI of the average)
    for P in sorted(d["protocol"].unique()):
        for c in CLASSES:
            for met in METS_ALL:
                ks = [(P, m, c, met) for m in ORDER if (P, m, c, met) in reps]
                if not ks:
                    continue
                rep = np.mean([reps[k] for k in ks], 0)
                reps[(P, "mean", c, met)] = rep
                pt = np.mean([r["mean"] for r in rows if r["protocol"] == P and r["cls"] == c and r["metric"] == met
                              and r["model"] in ORDER])
                lo, hi = ci(rep)
                rows.append(dict(protocol=P, model="mean", cls=c, metric=met, mean=pt, lo=lo, hi=hi))
    S = pd.DataFrame(rows)
    for col in ("mean", "lo", "hi"):
        S.loc[S["metric"].isin(PCT) | S["metric"].isin(extra), col] *= 100
    S.to_csv(out / "class_summary.csv", index=False)

    # class-vs-class contrasts of the model mean (independent patient sets -> independent resamples)
    C = []
    for P in sorted(d["protocol"].unique()):
        for met in ("acc_rm_t", "eff_acc", "eff_drop", "retained", "energy", "point") + tuple(f"acc_rmd{r}_t" for r in radii):
            for c1, c2 in (("pituitary", "glioma"), ("meningioma", "glioma"), ("pituitary", "meningioma")):
                r = (reps[(P, "mean", c1, met)] - reps[(P, "mean", c2, met)]) * 100
                pt = (S.query("protocol==@P and model=='mean' and cls==@c1 and metric==@met")["mean"].iloc[0]
                      - S.query("protocol==@P and model=='mean' and cls==@c2 and metric==@met")["mean"].iloc[0])
                lo, hi = ci(r)
                C.append(dict(protocol=P, metric=met, contrast=f"{c1} - {c2}", diff=pt, lo=lo, hi=hi))
    # leaky minus grouped, per class (same patient resample for P0 and P1 -> paired)
    if {"P0", "P1"} <= set(d["protocol"]):
        for met in ("acc_orig", "acc_rm_t", "eff_acc", "eff_drop") + tuple(f"acc_rmd{r}_t" for r in radii):
            for c in CLASSES:
                r = (reps[("P0", "mean", c, met)] - reps[("P1", "mean", c, met)]) * 100
                pt = (S.query("protocol=='P0' and model=='mean' and cls==@c and metric==@met")["mean"].iloc[0]
                      - S.query("protocol=='P1' and model=='mean' and cls==@c and metric==@met")["mean"].iloc[0])
                lo, hi = ci(r)
                C.append(dict(protocol="P0-P1", metric=met, contrast=c, diff=pt, lo=lo, hi=hi))
    C = pd.DataFrame(C)
    C.to_csv(out / "class_contrasts.csv", index=False)

    # ---------------------------------------------------------------- markdown
    def cell(P, m, c, met, dec=1):
        r = S[(S.protocol == P) & (S.model == m) & (S.cls == c) & (S.metric == met)]
        if r.empty:
            return "-"
        r = r.iloc[0]
        return f"{r['mean']:.{dec}f} [{r['lo']:.{dec}f}, {r['hi']:.{dec}f}]"

    L = ["# Per-class occlusion / Grad-CAM audit (auto-generated by 04b_class_breakdown.py)", "",
         f"Source: {a.audit}. Cluster bootstrap over patients (B={a.B}), 95% CI. Percent units.",
         "acc = accuracy on the original image / with the tumour removed / with a size-matched control region removed; "
         "eff_acc = acc(control removed) - acc(tumour removed); retained = accuracy after tumour removal among originally "
         "correct slices; effect on p = drop of p(pred) when the tumour vs the control region is removed.", ""]
    g0 = d[(d.protocol == d.protocol.iloc[0]) & (d.model == ORDER[0])]
    L += ["| class | slices | patients | median tumour area (% of image) |", "|---|---|---|---|"]
    for c in CLASSES:
        q = g0[g0.cls == c]
        L.append(f"| {c} | {len(q)} | {q['pat'].nunique()} | {q['area'].median() * 100:.2f} |")
    L.append("")
    for P, title in (("P1", "P1 patient-grouped (primary)"), ("P0", "P0 random slice (leaky)")):
        if P not in set(d.protocol):
            continue
        L += [f"## {title}", "",
              "| model | class | acc orig | acc tumour removed | acc control removed | eff_acc | retained | effect on p | energy-in | pointing |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for m in ORDER + ["mean"]:
            for c in CLASSES:
                nm = NAMES.get(m, "**mean of 6 models**")
                L.append(f"| {nm} | {c} | " + " | ".join(cell(P, m, c, met) for met in
                         ("acc_orig", "acc_rm_t", "acc_rm_c", "eff_acc", "retained", "eff_drop", "energy", "point")) + " |")
        L.append("")
        L += [f"### {P}: class contrasts of the mean of 6 models (percentage points, 95% CI)", "",
              "| metric | contrast | difference |", "|---|---|---|"]
        for _, r in C[C.protocol == P].iterrows():
            L.append(f"| {r['metric']} | {r['contrast']} | {r['diff']:.1f} [{r['lo']:.1f}, {r['hi']:.1f}] |")
        L.append("")
    for P in [p for p in ("P1", "P0") if p in set(d.protocol)]:
        if radii:
            L += [f"## {P}: dilated tumour removal per class (mask grown by r px at 224 px; control = same-size region)", "",
                  "| model | class | tumour removed r=0 | " + " | ".join(f"tumour removed r={r} | control removed r={r} | eff r={r}" for r in radii) + " |",
                  "|---|---|---|" + "---|---|---|" * len(radii)]
            for m in ORDER + ["mean"]:
                for c in CLASSES:
                    L.append(f"| {NAMES.get(m, '**mean of 6 models**')} | {c} | {cell(P, m, c, 'acc_rm_t')} | " + " | ".join(
                        f"{cell(P, m, c, f'acc_rmd{r}_t')} | {cell(P, m, c, f'acc_rmd{r}_c')} | {cell(P, m, c, f'eff_acc_d{r}')}" for r in radii) + " |")
            L.append("")
        if any(x.startswith("as_") for x in extra):
            tags = [t for t in ["orig", "r0"] + [f"r{r}" for r in radii] if f"as_glioma_{t}" in extra]
            L += [f"## {P}: which class is predicted? (share of slices, %; orig = unmodified image, r0 = tumour removed, r<k> = dilated removal)", "",
                  "| model | true class | " + " | ".join(f"{t}: glioma / meningioma / pituitary" for t in tags) + " |",
                  "|---|---|" + "---|" * len(tags)]
            for m in ORDER + ["mean"]:
                for c in CLASSES:
                    L.append(f"| {NAMES.get(m, '**mean of 6 models**')} | {c} | " + " | ".join(
                        " / ".join(cell(P, m, c, f"as_{k}_{t}").split(" [")[0] for k in CLASSES) for t in tags) + " |")
            L += ["", f"95% CIs of every share are in class_summary.csv (metric as_<class>_<tag>).", ""]
    if (C.protocol == "P0-P1").any():
        L += ["## Leaky minus grouped (P0 - P1), mean of 6 models, per class (paired, 95% CI)", "",
              "| metric | class | P0 - P1 |", "|---|---|---|"]
        for _, r in C[C.protocol == "P0-P1"].iterrows():
            L.append(f"| {r['metric']} | {r['contrast']} | {r['diff']:.1f} [{r['lo']:.1f}, {r['hi']:.1f}] |")
        L.append("")
    if not any(x.startswith("as_") for x in extra):
        L += ["Note: this audit_images.csv has no predicted-class columns (older 04), so a high 'tumour removed' accuracy "
              "cannot be split into 'recognised from context' vs 'defaulted to this class'.", ""]
    (out / "class_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------------------------------------------------------- LaTeX (P1, mean of models + per model acc_rm_t)
    T = [r"\begin{table}[t]\centering\caption{Accuracy (\%) after removing the tumour, per class (P1, pooled 5-fold CV, "
         r"95\% patient-bootstrap CI).}\label{tab:perclass}", r"\setlength{\tabcolsep}{3pt}\footnotesize",
         r"\begin{tabular}{lccc}\toprule Model & Glioma & Meningioma & Pituitary\\\midrule"]
    for m in ORDER + ["mean"]:
        nm = NAMES.get(m, "Mean of 6")
        if m == "mean":
            T.append(r"\midrule")
        T.append(nm + " & " + " & ".join(cell("P1", m, c, "acc_rm_t") for c in CLASSES) + r"\\")
    T += [r"\bottomrule\end{tabular}\end{table}"]
    (out / "tab_perclass.tex").write_text("\n".join(T) + "\n", encoding="utf-8")

    # ---------------------------------------------------------------- figure
    if not a.no_figs:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        P = "P1" if "P1" in set(d.protocol) else sorted(set(d.protocol))[0]
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
        bars = [("acc_orig", "original", "#444444"), ("acc_rm_t", "tumour removed", "#D55E00"),
                ("acc_rm_c", "control region removed", "#56B4E9")]
        present = [m for m in ORDER if m in set(S["model"])]
        x = np.arange(len(present))
        w = 0.27
        for ax, c in zip(axes, CLASSES):
            for k_, (met, lab, col) in enumerate(bars):
                q = S[(S.protocol == P) & (S.cls == c) & (S.metric == met)].set_index("model").loc[present]
                ax.bar(x + (k_ - 1) * w, q["mean"], w, color=col, label=lab,
                       yerr=[q["mean"] - q["lo"], q["hi"] - q["mean"]], capsize=1.5, error_kw=dict(lw=0.7))
            ax.set_title(c)
            ax.set_xticks(x)
            ax.set_xticklabels([NAMES[m] for m in present], rotation=35, ha="right", fontsize=7)
            ax.set_ylim(0, 102)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Accuracy (%)")
        h, l_ = axes[0].get_legend_handles_labels()
        fig.legend(h, l_, loc="lower center", ncol=3, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(out / "fig_perclass_occ.pdf")
        fig.savefig(out / "fig_perclass_occ.png", dpi=200)
        plt.close(fig)
    print("done ->", out)


if __name__ == "__main__":
    main()
