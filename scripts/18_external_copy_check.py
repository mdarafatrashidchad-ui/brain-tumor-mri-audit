#!/usr/bin/env python3
"""
18_external_copy_check.py -- which BDNeuro images left by the hash rule (P3 == external) are still copies of Kaggle/Figshare images?

(a) normalized cross-correlation of 48x48 images (3x3 median, Gaussian 1.0) in 4 orientations;
(b) correlation of rank-transformed 40x40 images (Gaussian 1.5) in 4 orientations x 13 rotations (-30..30 degrees, step 5).
copy = (a) or (b) above 0.98;  probable_copy = (b) above 0.94;  no_match = the rest.
Null: 500 Figshare slices against slices of other patients (IDs compared without the trailing letter) through (b).
    python 18_external_copy_check.py --root <data folder with splits.csv and cache/*.npz> --out <csv>
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter, rotate
from scipy.stats import rankdata

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); root = Path(a.root)
df = pd.read_csv(root / "splits.csv", dtype=str, keep_default_na=False)


def images(ds, uids):
    z = np.load(root / "cache" / f"{ds}_224.npz"); pos = {u: i for i, u in enumerate(z["uids"].astype(str))}
    return z["arr"][[pos[u] for u in uids]]


def small(X, s, sg):
    return np.stack([np.asarray(Image.fromarray(gaussian_filter(median_filter(x, 3).astype("f4"), sg)).resize((s, s), Image.BILINEAR)) for x in X]).astype("f4")


def unit(x):
    x = x.reshape(len(x), -1).astype("f4"); x = x - x.mean(1, keepdims=True); return x / np.linalg.norm(x, axis=1, keepdims=True)


def ranks(x):
    return unit(np.stack([rankdata(np.round(v)) for v in x.reshape(len(x), -1)]))


OPS = {"none": lambda x: x, "flipLR": lambda x: x[:, :, ::-1], "flipUD": lambda x: x[:, ::-1], "rot180": lambda x: x[:, ::-1, ::-1]}


def best_rank(Q, bank, excl=None):
    v, i, o = np.full(len(Q), -1.0), np.zeros(len(Q), int), np.full(len(Q), "", dtype=object)
    for n, f in OPS.items():
        for ang in range(-30, 31, 5):
            q = f(Q) if ang == 0 else rotate(f(Q), ang, axes=(1, 2), reshape=False, order=1)
            c = ranks(q) @ bank.T
            if excl is not None: c[excl] = -1
            m = c.max(1); u = m > v; v[u], i[u], o[u] = m[u], c.argmax(1)[u], f"{n}{ang:+d}"
    return v, i, o


b = df[(df.dataset == "bdneuro") & (df.P3 == "external")]
src = pd.concat([df[(df.dataset == "kaggle") & (df.exact_dup_dropped.str.lower() != "true")], df[df.dataset == "figshare"]])
Xs = np.concatenate([images(d, src[src.dataset == d].uid) for d in ("kaggle", "figshare")]); Xb = images("bdneuro", b.uid)
S, Q = unit(small(Xs, 48, 1.0)), small(Xb, 48, 1.0)
v1, i1, o1 = np.full(len(b), -1.0), np.zeros(len(b), int), np.full(len(b), "", dtype=object)
for n, f in OPS.items():
    c = unit(f(Q)) @ S.T; m = c.max(1); u = m > v1; v1[u], i1[u], o1[u] = m[u], c.argmax(1)[u], n
s40 = small(Xs, 40, 1.5); v2, i2, o2 = best_rank(small(Xb, 40, 1.5), ranks(s40))
use1 = v1 > 0.98
idx, val, ori = np.where(use1, i1, i2), np.where(use1, v1, v2), np.where(use1, o1, o2)
st = np.where(use1 | (v2 > 0.98), "copy", np.where(v2 > 0.94, "probable_copy", "no_match"))
out = pd.DataFrame(dict(bdneuro_file=b.path.values, **{"class": b["class"].values}, status=st, partner_dataset=src.dataset.values[idx],
                        partner_file=src.path.values[idx], partner_class=src["class"].values[idx], orientation=ori, correlation=val.round(4)))
out.to_csv(a.out, index=False); print(out.status.value_counts().to_dict())
fs = df[df.dataset == "figshare"]; g = fs.patient.str.replace(r"(?<=\d)[A-Z]$", "", regex=True).tolist()
q = np.random.default_rng(3).choice(len(fs), 500, replace=False); F40 = s40[-len(fs):]
ex = np.array([[g[i] == h for h in g] for i in q]); n = best_rank(F40[q], ranks(F40), ex)[0]
print("null, other patients: 95/99/100 percentile", np.percentile(n, [95, 99, 100]).round(3))
