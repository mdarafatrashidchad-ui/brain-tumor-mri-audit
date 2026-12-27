#!/usr/bin/env python3
"""
04c_init_compare.py -- controlled test: does ImageNet pretraining change where / how much the model relies on the tumour?
Same architecture, same 5 CV folds, same test slices; only the initialisation differs.  No GPU.

Inputs: audit_images.csv of the ImageNet models (results_cam_cv2) and of the random-init models (results_cam_scratch),
both produced by 04_gradcam_audit.py --cv on P1.  Paired cluster bootstrap over patients (one resample for both).

    & $py 04c_init_compare.py --imagenet F:\\btumor\\results_cam_cv2\\audit_images.csv --random F:\\btumor\\results_cam_scratch\\audit_images.csv ^
          --splits F:\\btumor\\data\\splits.csv --out F:\\btumor\\results_cam_scratch\\compare
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

NAMES = {"mobilenetv3s": "MobileNetV3-S", "efficientnetb0": "EfficientNet-B0", "resnet18": "ResNet18"}
ARCH = list(NAMES)
CLASSES = ["glioma", "meningioma", "pituitary"]
METS = [("energy", "CAM energy in tumour"), ("point", "pointing hit"), ("acc_orig", "accuracy, original"),
        ("acc_rm_t", "accuracy, tumour removed"), ("acc_rm_c", "accuracy, control removed"),
        ("eff_acc", "tumour effect on accuracy (control - tumour removed)"), ("eff_drop", "tumour effect on p(pred)"),
        ("acc_rmd16_t", "accuracy, tumour + 16 px removed"), ("eff_acc_d16", "tumour+16px effect on accuracy"),
        ("as_glioma_r0", "share predicted glioma after tumour removal")]


def derive(d):
    d = d.copy()
    v = d["n_ctrl"] > 0
    d["acc_orig"] = d["corr"].where(v)
    d["acc_rm_t"] = d["rm_t_corr"].where(v)
    d["acc_rm_c"] = d["rm_c_corr"].where(v)
    d["eff_acc"] = d["acc_rm_c"] - d["acc_rm_t"]
    d["eff_drop"] = ((d["p_orig"] - d["rm_t_p"]) - (d["p_orig"] - d["rm_c_p"])).where(v)
    if "n_ctrl_d16" in d:
        vd = d["n_ctrl_d16"] > 0
        d["acc_rmd16_t"] = d["rmd16_t_corr"].where(vd)
        d["eff_acc_d16"] = d["rmd16_c_corr"].where(vd) - d["acc_rmd16_t"]
    if "rm_t_pred" in d:
        d["as_glioma_r0"] = (d["rm_t_pred"] == "glioma").astype(float).where(v)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imagenet", required=True)
    ap.add_argument("--random", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", default="P1")
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    sdf = pd.read_csv(a.splits, usecols=["uid", "group"], low_memory=False)
    gmap = dict(zip(sdf["uid"].astype(str), sdf["group"].astype(str)))
    D = {}
    for init, f in (("imagenet", a.imagenet), ("random", a.random)):
        d = pd.read_csv(f)
        d = d[(d["protocol"] == a.protocol) & d["model"].isin(ARCH)]
        D[init] = derive(d)
    # the two audits must cover exactly the same slices for every architecture
    for m in ARCH:
        u1 = set(D["imagenet"].loc[D["imagenet"].model == m, "uid"])
        u2 = set(D["random"].loc[D["random"].model == m, "uid"])
        assert u1 == u2 and len(u1) > 0, f"{m}: different test slices in the two audits ({len(u1)} vs {len(u2)})"
    pats = np.array(sorted({gmap[u] for u in D["imagenet"]["uid"].astype(str)}))
    pidx = {p: i for i, p in enumerate(pats)}
    W = rng.multinomial(len(pats), np.full(len(pats), 1 / len(pats)), size=a.B).astype(float)

    def boot(q, met):
        q = q[q[met].notna()]
        v = q[met].to_numpy(float)
        cl = q["uid"].astype(str).map(gmap).map(pidx).to_numpy()
        s_c, n_c = np.bincount(cl, v, len(pats)), np.bincount(cl, minlength=len(pats)).astype(float)
        return float(v.mean()) * 100, (W @ s_c) / np.maximum(W @ n_c, 1) * 100

    rows = []
    for subset in ["all"] + CLASSES:
        for met, lab in METS:
            if any(met not in D[i] for i in D):
                continue
            pts, reps = {}, {}
            for m in ARCH + ["mean"]:
                for init in ("imagenet", "random"):
                    if m == "mean":
                        pts[(m, init)] = np.mean([pts[(x, init)] for x in ARCH])
                        reps[(m, init)] = np.mean([reps[(x, init)] for x in ARCH], 0)
                        continue
                    q = D[init][D[init].model == m]
                    if subset != "all":
                        q = q[q["cls"] == subset]
                    pts[(m, init)], reps[(m, init)] = boot(q, met)
                d_ = reps[(m, "imagenet")] - reps[(m, "random")]
                p = min(1.0, 2 * min((d_ <= 0).mean(), (d_ >= 0).mean()))
                rows.append(dict(subset=subset, metric=met, label=lab, model=m,
                                 imagenet=pts[(m, "imagenet")], imagenet_lo=np.percentile(reps[(m, "imagenet")], 2.5),
                                 imagenet_hi=np.percentile(reps[(m, "imagenet")], 97.5),
                                 random=pts[(m, "random")], random_lo=np.percentile(reps[(m, "random")], 2.5),
                                 random_hi=np.percentile(reps[(m, "random")], 97.5),
                                 diff=pts[(m, "imagenet")] - pts[(m, "random")], lo=np.percentile(d_, 2.5),
                                 hi=np.percentile(d_, 97.5), p_boot=p))
    R = pd.DataFrame(rows)
    R.to_csv(out / "init_compare.csv", index=False)

    L = ["# ImageNet vs random initialisation: tumour reliance (auto-generated by 04c_init_compare.py)", "",
         f"Protocol {a.protocol}, pooled 5-fold CV test slices (identical for both initialisations). Paired cluster bootstrap "
         f"over {len(pats)} patients (B={a.B}). Percent / percentage points.", ""]
    for subset in ["all"] + CLASSES:
        L += [f"## {'all test slices' if subset == 'all' else subset}", "",
              "| metric | model | ImageNet | random | ImageNet - random | p |", "|---|---|---|---|---|---|"]
        for _, r in R[R.subset == subset].iterrows():
            L.append(f"| {r['label']} | {NAMES.get(r['model'], '**mean of 3**')} | {r['imagenet']:.1f} [{r['imagenet_lo']:.1f}, {r['imagenet_hi']:.1f}] | "
                     f"{r['random']:.1f} [{r['random_lo']:.1f}, {r['random_hi']:.1f}] | {r['diff']:.1f} [{r['lo']:.1f}, {r['hi']:.1f}] | {r['p_boot']:.4f} |")
        L.append("")
    L += ["p = two-sided bootstrap (approximate; 0.0000 = < 1/B). Many metrics are reported: read the CIs, do not "
          "treat single p-values as confirmatory."]
    (out / "init_compare.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("done ->", out)


if __name__ == "__main__":
    main()
