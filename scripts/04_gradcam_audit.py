#!/usr/bin/env python3
"""
04_gradcam_audit.py -- "Do the networks look at the tumour?"  (novelty N3)

Uses the Figshare tumour masks, so it audits the Figshare protocols only:
    P0 = random slice split (leaky),  P1 = patient-grouped split.
For every saved model (runs/<P>/<model>/s<seed>/model.pt) and every image of that run's TEST set it measures

 A. Grad-CAM grounding (CAM of the predicted class, last conv feature map, bilinear-upsampled to 224x224)
      energy_in : share of positive CAM mass that lies inside the tumour mask        (chance = tumour area fraction)
      point     : does the CAM maximum fall inside the mask ("pointing game")        (chance = area fraction)
      topk      : precision of the k highest-CAM pixels, k = mask area               (chance = area fraction)
      dice      : Dice overlap of (CAM >= 0.5*max) with the mask
      exc_*     : the metric minus the area-fraction chance level (0 = no better than a uniform map)
    plus a fixed "centre prior" blob as a trivial baseline (a model that only looks at the image centre).

 B. Causal occlusion test (does not rely on Grad-CAM being faithful)
      rm_t : tumour pixels replaced by the mean brain intensity
      rm_c : an equally shaped, equally sized region elsewhere in the brain (<=5 % overlap with the tumour,
             >=80 % inside the brain, up to 3 random placements) replaced the same way  -> control
      on_t / on_c : only the tumour / only the control region kept, everything else black
      rmd<r>_t / rmd<r>_c : the same with the tumour mask DILATED by r pixels (default r = 8 and 16 at 224 px,
             about 9 / 18 mm) and a size-matched control of the dilated region -> tests whether evidence just outside
             the annotated mask (oedema, mass effect) explains why some classes survive tumour removal
      *_pred : the class predicted after each manipulation (to see WHICH class a model falls back to)
    Reported: accuracy retained and drop of the probability of the originally predicted class.
    eff_drop = drop(tumour removed) - drop(control removed): >0 means the tumour matters more than a random
    brain region of the same shape and size.

Usage (F: drive, same venv as 03):
    & $py -m pip install --no-cache-dir matplotlib scipy      (once; scipy is normally already there)
    & $py 04_gradcam_audit.py --root F:\\btumor\\data --runs F:\\btumor\\runs --out F:\\btumor\\results_cam
    5-fold CV runs:  --runs F:\\btumor\\runs_cv --seeds 10 11 12 13 14 --cv --out F:\\btumor\\results_cam_cv

Outputs in --out:
    audit_images.csv      one row per (protocol, model, seed, test image)  -- all raw numbers
    audit_summary.csv     seed-mean, seed-SD and 95 % cluster-bootstrap CI (patients resampled) per protocol x model x subset x metric
    audit_p0_vs_p1.csv    P0 minus P1 for the main metrics (does the leaky split change where the model looks?)
    audit_summary.md      readable tables;  tab_grounding.tex
    fig_cam_examples, fig_grounding_cam, fig_grounding_occ  (.pdf/.png)
Re-running with --reuse skips the (slow) compute step and only rebuilds summaries/figures.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

import btcommon as B

DISPLAY = {"arch2": "Baseline-A", "arch5": "Baseline-B", "msdse": "MSD-SE", "mobilenetv3s": "MobileNetV3-S",
           "efficientnetb0": "EfficientNet-B0", "resnet18": "ResNet18", "center_prior": "Centre prior"}
COLORS = {"arch2": "#0072B2", "arch5": "#56B4E9", "msdse": "#D55E00", "mobilenetv3s": "#009E73",
          "efficientnetb0": "#E69F00", "resnet18": "#CC79A7"}
N_CTRL = 3


# ----------------------------------------------------------------------------- data helpers
def load_masks(root, rows, img):
    from PIL import Image
    M = np.zeros((len(rows), img, img), bool)
    for i, p in enumerate(rows["mask_path"].values):
        with Image.open(Path(root) / p) as im:
            g = im.convert("L").resize((img, img), Image.BILINEAR)      # same geometry as the image resize
        M[i] = np.asarray(g) >= 128
    return M


def brain_masks(X):
    from scipy import ndimage as ndi
    out = np.zeros(X.shape, bool)
    for i, x in enumerate(X):
        m = ndi.gaussian_filter(x.astype(np.float32), 2) > 10
        m = ndi.binary_fill_holes(ndi.binary_opening(m, iterations=2))
        out[i] = m if m.mean() > 0.05 else np.ones_like(m)
    return out


def control_regions(mask, brain, rng, k=N_CTRL, tries=300):
    """Same-shape copies of the tumour mask, translated to other places inside the brain."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return []
    H, W = mask.shape
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    out = []
    for _ in range(tries):
        dy, dx = int(rng.integers(-y0, H - y1)), int(rng.integers(-x0, W - x1))
        if dy == 0 and dx == 0:
            continue
        ny, nx = ys + dy, xs + dx
        if mask[ny, nx].mean() > 0.05 or brain[ny, nx].mean() < 0.8:
            continue
        r = np.zeros_like(mask)
        r[ny, nx] = True
        out.append(r)
        if len(out) == k:
            break
    return out


def build_variants(X, M, seed, brain=None):
    """Occluded / isolated versions of every test image (they do not depend on the model)."""
    n, H, W = X.shape
    brain = brain_masks(X) if brain is None else brain
    rng = np.random.default_rng(1000 + seed)
    rm_t = X.copy()
    on_t = np.zeros_like(X)
    rm_c = np.zeros((n, N_CTRL, H, W), np.uint8)
    on_c = np.zeros((n, N_CTRL, H, W), np.uint8)
    valid = np.zeros((n, N_CTRL), bool)
    for i in range(n):
        sel = brain[i] & ~M[i]
        fill = int(round(float(X[i][sel].mean()))) if sel.any() else int(X[i].mean())
        rm_t[i][M[i]] = fill
        on_t[i][M[i]] = X[i][M[i]]
        for j, r in enumerate(control_regions(M[i], brain[i], rng)):
            v = X[i].copy(); v[r] = fill; rm_c[i, j] = v
            o = np.zeros_like(X[i]); o[r] = X[i][r]; on_c[i, j] = o
            valid[i, j] = True
    return dict(rm_t=rm_t, on_t=on_t, rm_c=rm_c, on_c=on_c, valid=valid)


def disk(r):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (yy ** 2 + xx ** 2) <= r * r


def build_dilated(X, M, brain, seed, r):
    """Tumour mask dilated by r px (kept inside the brain) removed, plus size-matched controls of the DILATED region.
    Uses its own random generator, so the original control placements of build_variants are unchanged."""
    from scipy import ndimage as ndi
    n, H, W = X.shape
    rng = np.random.default_rng(5000 + 97 * r + seed)
    rm_t = X.copy()
    rm_c = np.zeros((n, N_CTRL, H, W), np.uint8)
    valid = np.zeros((n, N_CTRL), bool)
    area = np.zeros(n)
    st = disk(r)
    for i in range(n):
        Md = (ndi.binary_dilation(M[i], structure=st) & brain[i]) | M[i]
        area[i] = Md.mean()
        sel = brain[i] & ~Md
        fill = int(round(float(X[i][sel].mean()))) if sel.any() else int(X[i].mean())
        rm_t[i][Md] = fill
        for j, reg in enumerate(control_regions(Md, brain[i], rng)):
            v = X[i].copy(); v[reg] = fill; rm_c[i, j] = v
            valid[i, j] = True
    return dict(rm_t=rm_t, rm_c=rm_c, valid=valid, area=area)


# ----------------------------------------------------------------------------- model helpers
def load_model(path, dev):
    import torch
    ck = torch.load(path, map_location="cpu")
    m = B.build_model(ck["model"], len(ck["classes"]), ck["img"], pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.to(dev).eval(), ck["classes"], ck["model"]


def probs_of(model, X, dev, bs=64):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = B.prep(torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(dev), dev, train=False)
            out.append(torch.softmax(model(xb), 1).float().cpu())
    return torch.cat(out).numpy()


def gradcam(model, name, X, dev, bs=32):
    """Grad-CAM of the predicted class. Returns cam [n,H,W] (>=0, unnormalised), probs [n,k]."""
    import torch
    import torch.nn.functional as F
    layer = B.cam_layer(model, name)
    store = {}
    h = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    cams, probs = [], []
    try:
        for i in range(0, len(X), bs):
            xb = B.prep(torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(dev), dev, train=False)
            with torch.enable_grad():
                logits = model(xb)
                pred = logits.argmax(1)
                score = logits.gather(1, pred[:, None]).sum()
                g = torch.autograd.grad(score, store["a"])[0]
            a = store["a"].detach()
            w = g.mean((2, 3), keepdim=True)
            cam = F.relu((w * a).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=X.shape[1:], mode="bilinear", align_corners=False)[:, 0]
            cams.append(cam.float().cpu().numpy())
            probs.append(torch.softmax(logits.detach(), 1).float().cpu().numpy())
    finally:
        h.remove()
    return np.concatenate(cams), np.concatenate(probs)


# ----------------------------------------------------------------------------- CAM metrics
def cam_metrics(cam, mask):
    """cam [H,W] >=0, mask [H,W] bool -> dict"""
    area = mask.mean()
    k = int(mask.sum())
    mx = float(cam.max())
    if mx <= 0 or k == 0:                          # no positive evidence: behave like a uniform map
        return dict(area=area, energy=area, point=area, topk=area, dice=0.0, cam_zero=1)
    c = cam / mx
    energy = float(c[mask].sum() / c.sum())
    point = float(mask.flat[int(c.argmax())])
    flat = c.ravel()
    thr = np.partition(flat, flat.size - k)[flat.size - k]     # k-th largest value
    above = flat > thr
    ties = flat == thr
    in_above, n_above = (above & mask.ravel()).sum(), above.sum()
    in_ties, n_ties = (ties & mask.ravel()).sum(), ties.sum()
    topk = (in_above + (k - n_above) * in_ties / max(n_ties, 1)) / k          # expected value under random tie-breaking
    pm = c >= 0.5
    dice = 2.0 * (pm & mask).sum() / max(pm.sum() + k, 1)
    return dict(area=area, energy=energy, point=point, topk=float(topk), dice=float(dice), cam_zero=0)


def center_prior(H, W, sigma=0.25):
    yy, xx = np.mgrid[:H, :W]
    s = sigma * H
    return np.exp(-(((yy - (H - 1) / 2) ** 2 + (xx - (W - 1) / 2) ** 2) / (2 * s * s))).astype(np.float32)


# ----------------------------------------------------------------------------- compute stage
def compute(a, dev):
    df = pd.read_csv(Path(a.root) / "splits.csv")
    runs = Path(a.runs)
    out = []
    for P in a.protocols:
        for seed in a.seeds:
            col = f"{P}_s{seed}"
            rows = df[(df["dataset"] == "figshare") & (df[col] == "test")].reset_index(drop=True)
            if rows.empty:
                print(f"[skip] no test rows for {col}")
                continue
            img = 224
            X = B.load_subset(a.root, df, rows, img)
            M = load_masks(a.root, rows, img)
            keep = M.reshape(len(M), -1).sum(1) > 0
            if not keep.all():
                print(f"  {col}: dropping {(~keep).sum()} images with empty mask")
                rows, X, M = rows[keep].reset_index(drop=True), X[keep], M[keep]
            t0 = time.time()
            brain = brain_masks(X)
            V = build_variants(X, M, seed, brain)
            VD = {r: build_dilated(X, M, brain, seed, r) for r in a.dilate}
            nval = V["valid"].sum(1)
            print(f"\n=== {P} seed {seed}: {len(rows)} test images; control region found for "
                  f"{(nval > 0).mean()*100:.1f}% (mean {nval.mean():.2f} of {N_CTRL})" +
                  "".join(f"; dilated r={r}: control found for {(VD[r]['valid'].sum(1) > 0).mean()*100:.1f}%" for r in a.dilate) +
                  f"  [{time.time()-t0:.0f}s]")
            cp = center_prior(img, img)
            for i in range(len(rows)):
                out.append(dict(protocol=P, model="center_prior", seed=seed, uid=rows.uid[i], cls=rows["class"][i], **cam_metrics(cp, M[i])))
            for mname in a.models:
                f = runs / P / mname / f"s{seed}" / "model.pt"
                if not f.exists():
                    print(f"  [missing] {f}")
                    continue
                t1 = time.time()
                model, classes, _ = load_model(f, dev)
                cidx = {c: j for j, c in enumerate(classes)}
                y = np.array([cidx[c] for c in rows["class"]])
                cam, pr = gradcam(model, mname, X, dev)
                pred = pr.argmax(1)
                ar = np.arange(len(y))
                p_orig = pr[ar, pred]

                def after(arr):                              # arr [n,H,W] -> (p of original pred class, correct, predicted class)
                    q = probs_of(model, arr, dev)
                    return q[ar, pred], (q.argmax(1) == y).astype(float), q.argmax(1)
                rm_t_p, rm_t_c, rm_t_k = after(V["rm_t"])
                on_t_p, on_t_c, on_t_k = after(V["on_t"])

                def controls(arrs, valid):                   # mean over the valid control placements + class of placement 0
                    vi, vj = np.nonzero(valid)
                    nv = valid.sum(1)
                    p_s, c_s = np.zeros(len(y)), np.zeros(len(y))
                    k0 = np.full(len(y), -1)
                    if len(vi):
                        q = probs_of(model, arrs[vi, vj], dev)
                        np.add.at(p_s, vi, q[np.arange(len(vi)), pred[vi]])
                        np.add.at(c_s, vi, (q.argmax(1) == y[vi]).astype(float))
                        first = vj == 0
                        k0[vi[first]] = q[first].argmax(1)
                    nz = np.maximum(nv, 1)
                    return np.where(nv > 0, p_s / nz, np.nan), np.where(nv > 0, c_s / nz, np.nan), k0
                res = {key: controls(V[key], V["valid"]) for key in ("rm_c", "on_c")}
                dil = {}
                for r in a.dilate:
                    tp, tc, tk = after(VD[r]["rm_t"])
                    cp_, cc_, ck_ = controls(VD[r]["rm_c"], VD[r]["valid"])
                    dil[r] = dict(tp=tp, tc=tc, tk=tk, cp=cp_, cc=cc_, ck=ck_, nv=VD[r]["valid"].sum(1), area=VD[r]["area"])
                cname = lambda k: classes[k] if k >= 0 else ""
                for i in range(len(y)):
                    out.append(dict(protocol=P, model=mname, seed=seed, uid=rows.uid[i], cls=rows["class"][i],
                                    corr=float(pred[i] == y[i]), p_orig=float(p_orig[i]), n_ctrl=int(nval[i]),
                                    rm_t_p=float(rm_t_p[i]), rm_t_corr=float(rm_t_c[i]),
                                    rm_c_p=float(res["rm_c"][0][i]), rm_c_corr=float(res["rm_c"][1][i]),
                                    on_t_p=float(on_t_p[i]), on_t_corr=float(on_t_c[i]),
                                    on_c_p=float(res["on_c"][0][i]), on_c_corr=float(res["on_c"][1][i]),
                                    pred=classes[pred[i]], rm_t_pred=cname(rm_t_k[i]), rm_c_pred=cname(res["rm_c"][2][i]),
                                    on_t_pred=cname(on_t_k[i]),
                                    **{k_: v_ for r in a.dilate for k_, v_ in (
                                        (f"area_d{r}", float(dil[r]["area"][i])), (f"n_ctrl_d{r}", int(dil[r]["nv"][i])),
                                        (f"rmd{r}_t_p", float(dil[r]["tp"][i])), (f"rmd{r}_t_corr", float(dil[r]["tc"][i])),
                                        (f"rmd{r}_t_pred", cname(dil[r]["tk"][i])),
                                        (f"rmd{r}_c_p", float(dil[r]["cp"][i])), (f"rmd{r}_c_corr", float(dil[r]["cc"][i])),
                                        (f"rmd{r}_c_pred", cname(dil[r]["ck"][i])))},
                                    **cam_metrics(cam[i], M[i])))
                acc = np.mean(pred == y)
                m = [r for r in out[-len(y):]]
                print(f"  {mname:15s} acc {acc:.3f}  energy_in {np.mean([r['energy'] for r in m]):.3f} "
                      f"(area {np.mean([r['area'] for r in m]):.3f})  point {np.mean([r['point'] for r in m]):.3f}  "
                      f"acc: tumour-removed {np.nanmean(rm_t_c):.3f}  control-removed {np.nanmean(res['rm_c'][1]):.3f}  " +
                      "".join(f"dil{r}: {np.nanmean(dil[r]['tc']):.3f}/{np.nanmean(dil[r]['cc']):.3f}  " for r in a.dilate) +
                      f"[{time.time()-t1:.0f}s]")
                del model
                if dev == "xpu":
                    import torch
                    torch.xpu.empty_cache()
    d = pd.DataFrame(out)
    return d


# ----------------------------------------------------------------------------- summary stage
def derive(d):
    d = d.copy()
    for m in ("energy", "point", "topk"):
        d[f"exc_{m}"] = d[m] - d["area"]
    if "p_orig" in d:
        d["drop_t"] = d["p_orig"] - d["rm_t_p"]
        d["drop_c"] = d["p_orig"] - d["rm_c_p"]
        d["eff_drop"] = d["drop_t"] - d["drop_c"]
        v = d["n_ctrl"] > 0
        d["acc_orig_v"] = d["corr"].where(v)
        d["acc_rm_t_v"] = d["rm_t_corr"].where(v)
        d["acc_rm_c_v"] = d["rm_c_corr"]
        d["acc_on_t_v"] = d["on_t_corr"].where(v)
        d["acc_on_c_v"] = d["on_c_corr"]
        d["eff_acc"] = d["acc_rm_c_v"] - d["acc_rm_t_v"]
    for c in d.columns:
        if c.startswith("n_ctrl_d"):
            r = c[len("n_ctrl_d"):]
            v = d[c] > 0
            d[f"acc_rmd{r}_t_v"] = d[f"rmd{r}_t_corr"].where(v)
            d[f"acc_rmd{r}_c_v"] = d[f"rmd{r}_c_corr"].where(v)
            d[f"eff_acc_d{r}"] = d[f"acc_rmd{r}_c_v"] - d[f"acc_rmd{r}_t_v"]
            d[f"eff_drop_d{r}"] = ((d["p_orig"] - d[f"rmd{r}_t_p"]) - (d["p_orig"] - d[f"rmd{r}_c_p"])).where(v)
            d[f"areafrac_d{r}"] = d[f"area_d{r}"]
    return d


def dil_radii(d):
    return sorted(int(c[len("n_ctrl_d"):]) for c in d.columns if c.startswith("n_ctrl_d"))


METRICS = ["energy", "area", "exc_energy", "point", "exc_point", "topk", "exc_topk", "dice", "drop_t", "drop_c", "eff_drop",
           "acc_orig_v", "acc_rm_t_v", "acc_rm_c_v", "eff_acc", "acc_on_t_v", "acc_on_c_v"]
METRICS_D = ["acc_rmd{r}_t_v", "acc_rmd{r}_c_v", "eff_acc_d{r}", "eff_drop_d{r}", "areafrac_d{r}"]
CONTRAST = ["exc_energy", "exc_point", "exc_topk", "eff_drop", "eff_acc", "acc_on_t_v"]


def summarize(d, B_, rng, gmap, pool=False):
    """Cluster bootstrap (whole patients are resampled: slices of one patient are not independent).
    pool=True (5-fold CV): all folds are pooled into one out-of-fold set; the SAME patient resample is used for every
    protocol / model / subset (one weight vector per patient), so P0-vs-P1 contrasts are paired."""
    rows, reps = [], {}
    if pool:
        pats = np.array(sorted({gmap[u] for u in d["uid"].astype(str)}))
        pidx = {p: i for i, p in enumerate(pats)}
        W_all = rng.multinomial(len(pats), np.full(len(pats), 1.0 / len(pats)), size=B_).astype(float)
    for (P, m), g in d.groupby(["protocol", "model"]):
        for subset in ("all", "correct"):
            gs = g if subset == "all" else g[g["corr"] == 1]
            if m == "center_prior" and subset == "correct":
                continue
            seeds = sorted(gs.seed.unique())
            for met in METRICS + [x.format(r=r) for r in dil_radii(d) for x in METRICS_D]:
                if met not in gs or gs[met].notna().sum() == 0:
                    continue
                per, rep = [], []
                if pool:
                    q = gs[gs[met].notna()]
                    if len(q):
                        v = q[met].to_numpy(float)
                        cl = q["uid"].astype(str).map(gmap).map(pidx).to_numpy()
                        P_ = len(pats)
                        s_c, n_c = np.bincount(cl, v, P_), np.bincount(cl, minlength=P_).astype(float)
                        per_fold = [qq[met].mean() for _, qq in q.groupby("seed")]
                        per = [float(v.mean())]
                        rep = [(W_all @ s_c) / np.maximum(W_all @ n_c, 1)]
                        fold_sd = float(np.std(per_fold, ddof=1)) if len(per_fold) > 1 else np.nan
                else:
                    fold_sd = None
                for s in ([] if pool else seeds):
                    q = gs[(gs.seed == s) & gs[met].notna()]
                    if len(q) == 0:
                        continue
                    v = q[met].to_numpy(float)
                    cl = pd.factorize(q["uid"].astype(str).map(gmap))[0]
                    C = int(cl.max()) + 1
                    s_c, n_c = np.bincount(cl, v, C), np.bincount(cl, minlength=C).astype(float)
                    W = rng.multinomial(C, np.full(C, 1.0 / C), size=B_).astype(float)
                    per.append(v.mean())
                    rep.append((W @ s_c) / np.maximum(W @ n_c, 1))
                if not per:
                    continue
                rep = np.mean(rep, 0)
                reps[(P, m, subset, met)] = rep
                rows.append(dict(protocol=P, model=m, subset=subset, metric=met, mean=float(np.mean(per)),
                                 sd_seed=(fold_sd if pool else (float(np.std(per, ddof=1)) if len(per) > 1 else np.nan)),
                                 lo=float(np.percentile(rep, 2.5)), hi=float(np.percentile(rep, 97.5)),
                                 n=int(gs[met].notna().sum() / (1 if pool else max(len(seeds), 1))), seeds=(len(seeds) if pool else len(per))))
    S = pd.DataFrame(rows)
    c = []
    for m in [x for x in d.model.unique() if x != "center_prior"]:
        for subset in ("all", "correct"):
            for met in CONTRAST:
                a, b = reps.get(("P0", m, subset, met)), reps.get(("P1", m, subset, met))
                if a is None or b is None:
                    continue
                dd = a - b
                p0 = S[(S.protocol == "P0") & (S.model == m) & (S.subset == subset) & (S.metric == met)]["mean"].iloc[0]
                p1 = S[(S.protocol == "P1") & (S.model == m) & (S.subset == subset) & (S.metric == met)]["mean"].iloc[0]
                c.append(dict(model=m, subset=subset, metric=met, P0=p0, P1=p1, P0_minus_P1=p0 - p1,
                              lo=float(np.percentile(dd, 2.5)), hi=float(np.percentile(dd, 97.5))))
    return S, pd.DataFrame(c)


def get(S, P, m, subset, met):
    r = S[(S.protocol == P) & (S.model == m) & (S.subset == subset) & (S.metric == met)]
    return r.iloc[0] if len(r) else None


def cell(S, P, m, subset, met, scale=100, dec=1, ci=True):
    r = get(S, P, m, subset, met)
    if r is None:
        return "-"
    s = f"{scale*r['mean']:.{dec}f}"
    return s + (f" [{scale*r['lo']:.{dec}f}, {scale*r['hi']:.{dec}f}]" if ci else "")


def write_md(S, C, out, a):
    L = ["# Grad-CAM / occlusion audit (auto-generated by 04_gradcam_audit.py)", "",
         f"Figshare test images only (masks available). Cluster bootstrap B={a.B} (whole patients resampled), 95% CI (test-set sampling only); {"pooled out-of-fold over the 5 CV folds, same patient resample for every model/protocol" if a.cv else "mean of the training seeds"}.",
         "Percent units unless stated. 'chance' = tumour area fraction (value of a uniform CAM). "
         "Occlusion columns use only images for which a control region could be placed.", ""]
    models = [m for m in ["center_prior"] + a.models]
    for P, title in (("P1", "P1 patient-grouped split (primary)"), ("P0", "P0 random slice split (leaky)")):
        for subset in ("all", "correct"):
            L += [f"## {title} -- {'all test images' if subset == 'all' else 'correctly classified test images'}", "",
                  "| model | energy-in | chance | pointing | top-k prec. | Dice@0.5 | acc orig | acc tumour removed | acc control removed | acc tumour only | acc control only | effect on p(pred) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for m in models:
                if m == "center_prior" and subset == "correct":
                    continue
                if get(S, P, m, subset, "energy") is None:
                    continue
                L.append("| " + " | ".join([DISPLAY[m], cell(S, P, m, subset, "energy"), cell(S, P, m, subset, "area", ci=False),
                                            cell(S, P, m, subset, "point"), cell(S, P, m, subset, "topk"), cell(S, P, m, subset, "dice"),
                                            cell(S, P, m, subset, "acc_orig_v", ci=False), cell(S, P, m, subset, "acc_rm_t_v"),
                                            cell(S, P, m, subset, "acc_rm_c_v"), cell(S, P, m, subset, "acc_on_t_v"),
                                            cell(S, P, m, subset, "acc_on_c_v"), cell(S, P, m, subset, "eff_drop")]) + " |")
            L.append("")
    radii = sorted({int(x[len("eff_acc_d"):]) for x in S["metric"].unique() if x.startswith("eff_acc_d")})
    if radii:
        L += ["## Dilated tumour removal (mask grown by r pixels at 224 px, kept inside the brain) -- all test images", "",
              "Control = same-shape copy of the DILATED region elsewhere in the brain. eff = acc(control removed) - acc(tumour removed).", ""]
        for P in ("P1", "P0"):
            hdr = "| model | acc orig | r=0: tumour / control removed | eff r=0 | " + " | ".join(
                f"r={r}: region % of image | r={r}: tumour / control removed | eff r={r}" for r in radii) + " |"
            L += [f"### {P}", "", hdr, "|---" * (3 + 3 * len(radii) + 1) + "|"]
            for m in a.models:
                if get(S, P, m, "all", "acc_rm_t_v") is None:
                    continue
                cells = [DISPLAY[m], cell(S, P, m, "all", "acc_orig_v", ci=False),
                         f"{cell(S, P, m, 'all', 'acc_rm_t_v', ci=False)} / {cell(S, P, m, 'all', 'acc_rm_c_v', ci=False)}",
                         cell(S, P, m, "all", "eff_acc")]
                for r in radii:
                    cells += [cell(S, P, m, "all", f"areafrac_d{r}", ci=False),
                              f"{cell(S, P, m, 'all', f'acc_rmd{r}_t_v', ci=False)} / {cell(S, P, m, 'all', f'acc_rmd{r}_c_v', ci=False)}",
                              cell(S, P, m, "all", f"eff_acc_d{r}")]
                L.append("| " + " | ".join(cells) + " |")
            L.append("")
        L += ["Per-class results and the class predicted after removal: run 04b_class_breakdown.py on audit_images.csv.", ""]
    if len(C):
        L += ["## Does the leaky split change where the model looks? (P0 minus P1, 'all' images, 95% CI)", "",
              "| model | metric | P0 | P1 | P0-P1 [95% CI] |", "|---|---|---|---|---|"]
        for _, r in C[C.subset == "all"].iterrows():
            L.append(f"| {DISPLAY[r.model]} | {r.metric} | {100*r.P0:.1f} | {100*r.P1:.1f} | {100*r.P0_minus_P1:.1f} [{100*r.lo:.1f}, {100*r.hi:.1f}] |")
    (out / "audit_summary.md").write_text("\n".join(L) + "\n")


def write_tex(S, out, a):
    L = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
         "Model & Energy-in & Point. & Acc. orig. & Acc. no tumour & Acc. no ctrl. & Acc. tumour only \\\\", "\\midrule"]
    for m in ["center_prior"] + a.models:
        if get(S, "P1", m, "all", "energy") is None:
            continue
        if m == "center_prior":
            L.append(" & ".join([DISPLAY[m], cell(S, "P1", m, "all", "energy", ci=False), cell(S, "P1", m, "all", "point", ci=False), "-", "-", "-", "-"]) + " \\\\")
            L.append("\\midrule")
            continue
        L.append(" & ".join([DISPLAY[m]] + [cell(S, "P1", m, "all", k, ci=False) for k in
                                           ("energy", "point", "acc_orig_v", "acc_rm_t_v", "acc_rm_c_v", "acc_on_t_v")]) + " \\\\")
    area = get(S, "P1", a.models[0], "all", "area")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_grounding.tex").write_text("\n".join(L) + "\n")


def figures(S, out, a, dev, df_root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    models = [m for m in a.models if get(S, "P1", m, "all", "energy") is not None]
    x = np.arange(len(models))
    names = [DISPLAY[m] for m in models]

    def save(fig, n):
        fig.tight_layout(); fig.savefig(out / f"{n}.pdf"); fig.savefig(out / f"{n}.png", dpi=200); plt.close(fig)

    # CAM grounding bars
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for ax, met, lab in zip(axs, ("energy", "point"), ("CAM energy inside tumour (%)", "Pointing-game hit rate (%)")):
        for k, (P, col, t) in enumerate((("P0", "#999999", "P0 random split"), ("P1", "#0072B2", "P1 patient-grouped"))):
            r = [get(S, P, m, "all", met) for m in models]
            v = np.array([100 * q["mean"] for q in r]); lo = np.array([100 * q["lo"] for q in r]); hi = np.array([100 * q["hi"] for q in r])
            ax.bar(x + (k - 0.5) * 0.38, v, 0.38, yerr=[v - lo, hi - v], capsize=1.5, color=col, label=t, error_kw={"lw": 0.7})
        ch = get(S, "P1", models[0], "all", "area")
        cp = get(S, "P1", "center_prior", "all", met)
        if ch is not None:
            ax.axhline(100 * ch["mean"], color="k", ls=":", lw=0.8, label="chance (uniform map)")
        if cp is not None:
            ax.axhline(100 * cp["mean"], color="#D55E00", ls="--", lw=0.8, label="centre-blob baseline")
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha="right"); ax.set_ylabel(lab)
    axs[0].legend(frameon=False, loc="upper left", fontsize=6)
    save(fig, "fig_grounding_cam")

    # occlusion bars
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    var = [("acc_orig_v", "original", "#444444"), ("acc_rm_t_v", "tumour removed", "#D55E00"),
           ("acc_rm_c_v", "control region removed", "#56B4E9"), ("acc_on_t_v", "tumour only", "#0072B2"), ("acc_on_c_v", "control region only", "#BBBBBB")]
    for ax, P, t in zip(axs, ("P0", "P1"), ("P0 random split", "P1 patient-grouped")):
        for k, (met, lab, col) in enumerate(var):
            r = [get(S, P, m, "all", met) for m in models]
            v = np.array([100 * q["mean"] for q in r]); lo = np.array([100 * q["lo"] for q in r]); hi = np.array([100 * q["hi"] for q in r])
            ax.bar(x + (k - 2) * 0.16, v, 0.16, yerr=[v - lo, hi - v], capsize=1, color=col, label=lab, error_kw={"lw": 0.5})
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha="right"); ax.set_title(t, fontsize=8)
    axs[0].set_ylabel("Accuracy (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=6.5, loc="lower center", ncol=len(var))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "fig_grounding_occ.pdf"); fig.savefig(out / "fig_grounding_occ.png", dpi=200); plt.close(fig)

    # qualitative examples (P1, seed 0)
    try:
        examples(a, dev, df_root, out, plt)
    except Exception as e:
        print("  [warn] example figure failed:", repr(e)[:200])


def examples(a, dev, df_root, out, plt):
    d = pd.read_csv(Path(out) / "audit_images.csv")
    d = d[(d.protocol == "P1") & (d.seed == a.seeds[0]) & (d.model != "center_prior")]
    models = [m for m in a.models if (d.model == m).any()]
    if not models:
        return
    ok = d.pivot_table(index="uid", columns="model", values="corr")
    allok = ok.index[(ok[models] == 1).all(axis=1)]
    area = d[d.model == models[0]].set_index("uid")["area"]
    cls = d[d.model == models[0]].set_index("uid")["cls"]
    picks = []
    for c in ("glioma", "meningioma", "pituitary"):
        cand = [u for u in allok if cls[u] == c] or [u for u in cls.index if cls[u] == c]
        if not cand:
            continue
        cand = sorted(cand, key=lambda u: area[u])
        picks.append(cand[len(cand) // 2])
    df = pd.read_csv(Path(a.root) / "splits.csv")
    rows = df[df.uid.isin(picks)].set_index("uid").loc[picks].reset_index()
    X = B.load_subset(a.root, df, rows, 224)
    M = load_masks(a.root, rows, 224)
    cams = {}
    for m in models:
        model, classes, _ = load_model(Path(a.runs) / "P1" / m / f"s{a.seeds[0]}" / "model.pt", dev)
        cam, pr = gradcam(model, m, X, dev)
        cams[m] = (cam, [classes[j] for j in pr.argmax(1)])
    fig, axs = plt.subplots(len(picks), len(models) + 1, figsize=(7.0, 1.15 * len(picks) + 0.5))
    axs = np.atleast_2d(axs)
    for r in range(len(picks)):
        axs[r, 0].imshow(X[r], cmap="gray"); axs[r, 0].contour(M[r], levels=[0.5], colors="r", linewidths=0.7)
        axs[r, 0].set_ylabel(rows["class"][r], fontsize=7)
        for j, m in enumerate(models):
            cam = cams[m][0][r]
            cam = cam / cam.max() if cam.max() > 0 else cam
            axs[r, j + 1].imshow(X[r], cmap="gray"); axs[r, j + 1].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            axs[r, j + 1].contour(M[r], levels=[0.5], colors="w", linewidths=0.6)
    axs[0, 0].set_title("image + mask", fontsize=6.5)
    for j, m in enumerate(models):
        axs[0, j + 1].set_title(DISPLAY[m], fontsize=6.5)
    for ax in axs.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_cam_examples.pdf"); fig.savefig(out / "fig_cam_examples.png", dpi=200); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="data root (contains splits.csv)")
    ap.add_argument("--runs", required=True, help="runs folder written by 03_train_eval.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocols", nargs="+", default=["P0", "P1"], choices=["P0", "P1"])
    ap.add_argument("--models", nargs="+", default=B.MODEL_NAMES, choices=B.MODEL_NAMES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--device", default=None, help="xpu / cuda / cpu (default: auto)")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--cv", action="store_true", help="seeds are the 5 CV folds (10..14): pool them into one out-of-fold set")
    ap.add_argument("--dilate", nargs="*", type=int, default=[8, 16], help="extra removal with the mask dilated by r px (none: --dilate)")
    ap.add_argument("--reuse", action="store_true", help="reuse audit_images.csv, only redo summaries/figures")
    ap.add_argument("--no_figs", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device or B.pick_device()
    f = out / "audit_images.csv"
    if a.reuse and f.exists():
        d = pd.read_csv(f)
        print(f"reusing {f} ({len(d)} rows)")
    else:
        print("device:", dev)
        d = compute(a, dev)
        d.to_csv(f, index=False)
        print("saved", f, len(d), "rows")
    d = derive(d)
    sdf = pd.read_csv(Path(a.root) / "splits.csv")
    gmap = dict(zip(sdf["uid"].astype(str), sdf["group" if "group" in sdf else "patient"].astype(str)))
    S, C = summarize(d, a.B, np.random.default_rng(0), gmap, pool=a.cv)
    S.to_csv(out / "audit_summary.csv", index=False)
    C.to_csv(out / "audit_p0_vs_p1.csv", index=False)
    write_md(S, C, out, a)
    write_tex(S, out, a)
    if not a.no_figs:
        figures(S, out, a, dev, a.root)
    print("done ->", out)


if __name__ == "__main__":
    main()
