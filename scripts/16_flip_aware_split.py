#!/usr/bin/env python3
"""
16_flip_aware_split.py -- Kaggle split (P2) whose groups also join mirrored / upside-down copies.

pHash/dHash cannot match an image with its mirror image.  Here every pair of Kaggle images is compared by normalized cross-correlation
(3x3 median, Gaussian 1.0, 48x48 px) in four orientations (as is, left-right, up-down, 180 degrees), once on grey values and once on
rank-transformed values (tolerates contrast changes).  Pairs above --thr are joined with the existing hash groups by union-find.
Threshold 0.98: slices of different Figshare patients never exceeded it in any orientation.
New columns P2_s100, P2_s101, P2_s102 (random states 0, 1, 2; 70/15/15 as before).  Existing columns are not changed.
    python 16_flip_aware_split.py --root F:\\btumor\\data
"""
import argparse, importlib.util, shutil
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter
from scipy.stats import rankdata

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--thr", type=float, default=0.98)
ap.add_argument("--scripts", default=None)
ap.add_argument("--dry", action="store_true")
a = ap.parse_args()
root = Path(a.root)
sd = Path(a.scripts) if a.scripts else Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dd", sd / "02_dedup_split.py")
dd = importlib.util.module_from_spec(spec); spec.loader.exec_module(dd)

df = pd.read_csv(root / "splits.csv", dtype=str, keep_default_na=False)
z = np.load(root / "cache" / "kaggle_224.npz")
pos = {u: i for i, u in enumerate(z["uids"].astype(str))}
idx = np.where((df["dataset"] == "kaggle") & (df["exact_dup_dropped"].str.lower() != "true"))[0]
arr = z["arr"][[pos[u] for u in df.loc[idx, "uid"]]]
S = np.stack([np.asarray(Image.fromarray(gaussian_filter(median_filter(x, 3).astype("f4"), 1.0)).resize((48, 48), Image.BILINEAR)) for x in arr]).astype("f4")


def unit(x):
    x = x.reshape(len(x), -1); x = x - x.mean(1, keepdims=True)
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype("f4")


def ranks(x):
    return np.stack([rankdata(np.round(v)) for v in x.reshape(len(x), -1)]).astype("f4").reshape(x.shape)


OPS = {"same": lambda x: x, "mirror": lambda x: x[:, :, ::-1], "upside_down": lambda x: x[:, ::-1], "rot180": lambda x: x[:, ::-1, ::-1]}
pairs = {}
for name, base in (("grey", S), ("rank", ranks(S))):
    U = unit(base)
    for op, f in OPS.items():
        V = unit(f(base))
        for s in range(0, len(V), 1000):
            i, j = np.nonzero(V[s:s + 1000] @ U.T > a.thr)
            i = i + s; k = i < j
            for p in zip(i[k].tolist(), j[k].tolist()):
                pairs.setdefault(p, op)
y = df.loc[idx, "class"].values; g0 = df.loc[idx, "group"].values
print("copy pairs:", len(pairs), pd.Series(list(pairs.values())).value_counts().to_dict(), "| label agreement %.4f" % np.mean([y[i] == y[j] for i, j in pairs]))
dsu = dd.DSU(len(idx)); first = {}
for i, g in enumerate(g0):
    if g in first: dsu.union(first[g], i)
    else: first[g] = i
for i, j in pairs: dsu.union(i, j)
g = np.array([dsu.find(i) for i in range(len(idx))])
sz = pd.Series(g).value_counts()
print(f"images {len(idx)}; hash groups {len(first)}; flip-aware groups {len(sz)}; largest {sz.head(5).tolist()}")


def crossing(col):
    te = {p for ij in pairs for p, q in (ij, ij[::-1]) if col[p] == "test" and col[q] == "train"}
    return len(te), int((col == "test").sum())


o = df.loc[idx, "orig_split"].values
print("Kaggle official split: test images with a copy in train:", crossing(o))
for s in range(3):
    print(f"old P2_s{s}: test images with a copy in train:", crossing(df.loc[idx, f'P2_s{s}'].values))
for s in range(3):
    lab = dd.fold_assign(y, g, s, True, 20)
    assert all(len(set(lab[g == q])) == 1 for q in sz.index[:300])
    print(f"new P2_s{100 + s}:", pd.Series(lab).value_counts().to_dict(), "crossing", crossing(lab), "test by class", pd.Series(y[lab == 'test']).value_counts().to_dict())
    col = np.full(len(df), "", dtype=object); col[idx] = lab; df[f"P2_s{100 + s}"] = col
if not a.dry:
    out = root.parent / "review"; out.mkdir(exist_ok=True)
    pth = df.loc[idx, "path"].values
    pd.DataFrame([(pth[i], pth[j], y[i], y[j], op) for (i, j), op in pairs.items()], columns=["file_a", "file_b", "class_a", "class_b", "orientation"]).to_csv(out / "kaggle_internal_copies.csv", index=False)
    bak = root / "splits_before_flipaware.csv"
    if not bak.exists(): shutil.copy(root / "splits.csv", bak)
    tmp = root / "splits.tmp"; df.to_csv(tmp, index=False); tmp.replace(root / "splits.csv"); print("splits.csv updated")
