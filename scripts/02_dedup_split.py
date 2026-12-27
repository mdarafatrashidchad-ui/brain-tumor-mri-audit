#!/usr/bin/env python3
"""
02_dedup_split.py -- near-duplicate detection, cross-source overlap, leakage report and splits.

Run AFTER 01_get_data.py --verify (needs manifest_figshare.csv and manifest_images.csv).

    !pip -q install imagehash scikit-learn h5py pillow tqdm pandas numpy scipy
    !python 02_dedup_split.py --root /content/drive/MyDrive/btumor/data

What it does
------------
1. Converts Figshare .mat -> 8-bit PNG (+ tumor mask PNG) under ROOT/figshare_png, ROOT/figshare_mask.
2. Computes pHash + dHash for every image (Figshare-PNG, Kaggle, BDNeuro).
3. Finds near-duplicate pairs (Hamming <= THR on pHash AND dHash) and builds a leakage report:
     * Kaggle original Training/Testing split: how many test images have a near-duplicate in train
     * Kaggle vs Figshare overlap (Kaggle contains Figshare images)
     * BDNeuro vs Figshare/Kaggle overlap (external-set contamination)
     * Figshare: random-slice split vs patient-grouped split (patient leakage)
   at several thresholds (sensitivity analysis, so the threshold is not arbitrary).
4. Writes splits.csv with, per image and per seed:
     P0_s{k}  Figshare, random slice-level stratified split (the "old" protocol)
     P1_s{k}  Figshare, patient-grouped stratified split
     P2_s{k}  Kaggle (exact dups dropped), near-duplicate-cluster-grouped stratified split
     P3       BDNeuro external test flag ('external' | 'excluded' if it overlaps a training source)
   plus flags: orig_split, exact_dup_dropped, in_figshare_overlap, ext_overlap.
5. Writes leakage_report.json and leakage_report.md (tables ready for the paper).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

TABLE16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)
THRESHOLDS = [0, 2, 4, 6, 8, 10]


# ------------------------------------------------------------------ Figshare conversion
def read_mat_full(path):
    """Return image(2D), mask(2D bool), label(int), pid(str)."""
    try:
        import h5py
        with h5py.File(path, "r") as f:
            d = f["cjdata"]
            img = np.array(d["image"]).T          # MATLAB v7.3 stores column-major
            msk = np.array(d["tumorMask"]).T
            lab = int(d["label"][0][0])
            pid = "".join(chr(int(c)) for c in d["PID"][:].flatten())
            return img, msk > 0, lab, pid
    except Exception:
        from scipy.io import loadmat
        m = loadmat(path, struct_as_record=False, squeeze_me=True)["cjdata"]
        return np.asarray(m.image), np.asarray(m.tumorMask) > 0, int(m.label), str(m.PID)


def to_uint8(img):
    x = img.astype(np.float32)
    lo, hi = np.percentile(x, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    return (np.clip((x - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def convert_figshare(root, man_fig):
    png_dir, msk_dir = root / "figshare_png", root / "figshare_mask"
    png_dir.mkdir(exist_ok=True)
    msk_dir.mkdir(exist_ok=True)
    rows = []
    from tqdm import tqdm
    for _, r in tqdm(man_fig.iterrows(), total=len(man_fig), desc="figshare mat->png"):
        if str(r["label_code"]) == "ERR":
            print("  skip unreadable:", r["relpath"])
            continue
        stem = Path(r["relpath"]).stem
        p_png, p_msk = png_dir / f"{stem}.png", msk_dir / f"{stem}.png"
        if not (p_png.exists() and p_msk.exists()):
            img, msk, _, _ = read_mat_full(root / r["relpath"])
            Image.fromarray(to_uint8(img)).save(p_png)
            Image.fromarray((msk.astype(np.uint8) * 255)).save(p_msk)
        rows.append(dict(uid=f"fs_{stem}", dataset="figshare", path=str(p_png.relative_to(root)),
                         mask_path=str(p_msk.relative_to(root)), **{"class": r["class"]},
                         patient=str(r["patient_id"]), orig_split="", md5=""))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ hashing / pairs
def hash_images(root, paths):
    import imagehash
    from tqdm import tqdm
    ph, dh = np.zeros(len(paths), np.uint64), np.zeros(len(paths), np.uint64)
    for i, p in enumerate(tqdm(paths, desc="hashing")):
        with Image.open(root / p) as im:
            g = im.convert("L")
            ph[i] = np.uint64(int(str(imagehash.phash(g)), 16))
            dh[i] = np.uint64(int(str(imagehash.dhash(g)), 16))
    return ph, dh


def popcount64(x):
    x = x.astype(np.uint64)
    return (TABLE16[(x & np.uint64(0xFFFF)).astype(np.intp)].astype(np.uint16)
            + TABLE16[((x >> np.uint64(16)) & np.uint64(0xFFFF)).astype(np.intp)]
            + TABLE16[((x >> np.uint64(32)) & np.uint64(0xFFFF)).astype(np.intp)]
            + TABLE16[((x >> np.uint64(48)) & np.uint64(0xFFFF)).astype(np.intp)])


def hamming_pairs(ph, dh, thr_max, chunk=512):
    """All pairs i<j with pHash distance <= thr_max; returns arrays (i, j, dp, dd)."""
    n = len(ph)
    I, J, DP, DD = [], [], [], []
    cols = np.arange(n)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        d = popcount64(np.bitwise_xor(ph[s:e, None], ph[None, :]))
        rows = np.arange(s, e)[:, None]
        ii, jj = np.nonzero((d <= thr_max) & (cols[None, :] > rows))
        if len(ii):
            gi = ii + s
            I.append(gi); J.append(jj)
            DP.append(d[ii, jj])
            DD.append(popcount64(np.bitwise_xor(dh[gi], dh[jj])))
    if not I:
        z = np.zeros(0, int)
        return z, z, z, z
    return np.concatenate(I), np.concatenate(J), np.concatenate(DP), np.concatenate(DD)


def edges_at(pairs, t, mode):
    I, J, DP, DD = pairs
    m = DP <= t
    if mode == "and":
        m &= DD <= t
    return I[m], J[m]


class DSU:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


# ------------------------------------------------------------------ splitting
def fold_assign(y, groups, seed, grouped, folds, ftr=0.70, fva=0.85):
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    n = len(y)
    fold = np.zeros(n, int)
    if grouped:
        it = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed).split(np.zeros(n), y, groups)
    else:
        it = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(np.zeros(n), y)
    for f, (_, te) in enumerate(it):
        fold[te] = f
    a, b = int(round(ftr * folds)), int(round(fva * folds))
    return np.where(fold < a, "train", np.where(fold < b, "val", "test"))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--thr", type=int, default=6, help="operating near-duplicate threshold (Hamming bits, 64-bit hashes)")
    ap.add_argument("--mode", choices=["and", "p"], default="and", help="and = pHash AND dHash within thr; p = pHash only")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, default=20, help="fold count used to cut 70/15/15 (20 -> 14/3/3)")
    a = ap.parse_args()
    root = Path(a.root)

    man_fig = pd.read_csv(root / "manifest_figshare.csv") if (root / "manifest_figshare.csv").exists() else None
    man_img = pd.read_csv(root / "manifest_images.csv") if (root / "manifest_images.csv").exists() else None
    if man_fig is None or man_img is None:
        sys.exit("Run 01_get_data.py --verify first (manifest files missing).")

    # ---- assemble one table ------------------------------------------------
    parts = [convert_figshare(root, man_fig)]
    for ds in ["kaggle_nickparvar", "bdneuro"]:
        m = man_img[man_img["dataset"] == ds].sort_values("relpath")
        if m.empty:
            print(f"[warn] {ds} missing in manifest_images.csv")
            continue
        parts.append(pd.DataFrame(dict(
            uid=[f"{'kg' if ds.startswith('kaggle') else 'bd'}_{i}" for i in range(len(m))],
            dataset="kaggle" if ds.startswith("kaggle") else "bdneuro",
            path=m["relpath"].values, mask_path="", **{"class": m["class"].values},
            patient="", orig_split=m["split"].values, md5=m["md5"].values)))
    df = pd.concat(parts, ignore_index=True)
    df["exact_dup_dropped"] = False
    for ds in ["kaggle", "bdneuro"]:
        sel = df["dataset"] == ds
        df.loc[sel, "exact_dup_dropped"] = df[sel].duplicated("md5", keep="first")
    print(df.groupby(["dataset", "class"]).size())

    # ---- hashing + pairs ---------------------------------------------------
    ph, dh = hash_images(root, df["path"].tolist())
    df["phash"] = [f"{int(x):016x}" for x in ph]
    pairs = hamming_pairs(ph, dh, max(THRESHOLDS))
    print(f"candidate pairs (pHash<= {max(THRESHOLDS)}): {len(pairs[0])}")
    ds_arr = df["dataset"].values
    sp_arr = df["orig_split"].values
    keep = ~df["exact_dup_dropped"].values  # exact duplicates are removed before analysis

    report = {"operating_threshold": a.thr, "mode": a.mode, "thresholds": THRESHOLDS,
              "counts": {k: int(v) for k, v in df[keep].groupby("dataset").size().items()},
              "exact_dups_dropped": {k: int(v) for k, v in df[df["exact_dup_dropped"]].groupby("dataset").size().items()}}
    sens = {"kaggle_test_with_neardup_in_train": [], "kaggle_with_neardup_in_figshare": [],
            "bdneuro_with_neardup_in_figshare_or_kaggle": [], "bdneuro_internal_cross_split_pairs": []}
    for t in THRESHOLDS:
        I, J = edges_at(pairs, t, a.mode)
        ok = keep[I] & keep[J]
        I, J = I[ok], J[ok]
        di, dj = ds_arr[I], ds_arr[J]
        # kaggle train/test
        m = (di == "kaggle") & (dj == "kaggle") & (sp_arr[I] != sp_arr[J]) & (np.isin(sp_arr[I], ["train", "test"])) & (np.isin(sp_arr[J], ["train", "test"]))
        test_idx = np.where(sp_arr[I[m]] == "test", I[m], J[m])
        sens["kaggle_test_with_neardup_in_train"].append(int(len(set(test_idx.tolist()))))
        # kaggle <-> figshare
        m = ((di == "kaggle") & (dj == "figshare")) | ((di == "figshare") & (dj == "kaggle"))
        kg = np.where(di[m] == "kaggle", I[m], J[m])
        sens["kaggle_with_neardup_in_figshare"].append(int(len(set(kg.tolist()))))
        # bdneuro <-> others
        m = ((di == "bdneuro") & (dj != "bdneuro")) | ((dj == "bdneuro") & (di != "bdneuro"))
        bd = np.where(di[m] == "bdneuro", I[m], J[m])
        sens["bdneuro_with_neardup_in_figshare_or_kaggle"].append(int(len(set(bd.tolist()))))
        m = (di == "bdneuro") & (dj == "bdneuro") & (sp_arr[I] != sp_arr[J])
        sens["bdneuro_internal_cross_split_pairs"].append(int(m.sum()))
    report["sensitivity"] = sens
    n_test_kg = int(((ds_arr == "kaggle") & (sp_arr == "test") & keep).sum())
    report["kaggle_orig_test_size"] = n_test_kg

    # ---- operating-threshold structures -----------------------------------
    I, J = edges_at(pairs, a.thr, a.mode)
    ok = keep[I] & keep[J]
    I, J = I[ok], J[ok]
    same = ds_arr[I] == ds_arr[J]
    df["in_figshare_overlap"] = False
    cross = ~same
    kg_hit = set()
    bd_hit = set()
    for i, j in zip(I[cross], J[cross]):
        di, dj = ds_arr[i], ds_arr[j]
        if {di, dj} == {"kaggle", "figshare"}:
            kg_hit.add(i if di == "kaggle" else j)
        if "bdneuro" in (di, dj):
            bd_hit.add(i if di == "bdneuro" else j)
    df.loc[list(kg_hit), "in_figshare_overlap"] = True
    df["ext_overlap"] = False
    df.loc[list(bd_hit), "ext_overlap"] = True

    # near-duplicate clusters inside each dataset (groups for the Kaggle split)
    dsu = DSU(len(df))
    for i, j in zip(I[same], J[same]):
        dsu.union(i, j)
    df["cluster"] = [dsu.find(i) for i in range(len(df))]
    df["group"] = np.where(df["dataset"] == "figshare", "p_" + df["patient"].astype(str),
                           df["dataset"] + "_c" + df["cluster"].astype(str))

    # ---- splits ------------------------------------------------------------
    for s in a.seeds:
        for name in ("P0", "P1", "P2"):
            df[f"{name}_s{s}"] = ""
    sel_f = (df["dataset"] == "figshare").values
    sel_k = ((df["dataset"] == "kaggle") & ~df["exact_dup_dropped"]).values
    for s in a.seeds:
        idx = np.where(sel_f)[0]
        y = df.loc[idx, "class"].values
        df.loc[idx, f"P0_s{s}"] = fold_assign(y, None, s, False, a.folds)
        df.loc[idx, f"P1_s{s}"] = fold_assign(y, df.loc[idx, "group"].values, s, True, a.folds)
        idk = np.where(sel_k)[0]
        yk = df.loc[idk, "class"].values
        df.loc[idk, f"P2_s{s}"] = fold_assign(yk, df.loc[idk, "group"].values, s, True, a.folds)
    df["P3"] = np.where(df["dataset"] != "bdneuro", "",
                        np.where(df["exact_dup_dropped"] | df["ext_overlap"] | (df["class"] == "unknown"),
                                 "excluded", "external"))

    # ---- leakage numbers for the paper (seed = first seed) -----------------
    s0 = a.seeds[0]
    fig = df[sel_f]
    leak = {}
    for name in ("P0", "P1"):
        tr = set(fig.loc[fig[f"{name}_s{s0}"] == "train", "patient"])
        te = fig[fig[f"{name}_s{s0}"] == "test"]
        leak[f"{name}_test_slices_with_patient_in_train"] = int(te["patient"].isin(tr).sum())
        leak[f"{name}_test_slices"] = int(len(te))
    # near-dup pairs crossing train/test inside Figshare
    for name in ("P0", "P1"):
        col = df[f"{name}_s{s0}"].values
        m = same & (ds_arr[I] == "figshare") & (((col[I] == "train") & (col[J] == "test")) | ((col[I] == "test") & (col[J] == "train")))
        leak[f"{name}_figshare_neardup_pairs_across_train_test"] = int(m.sum())
    pk = df[sel_k]
    col = df[f"P2_s{s0}"].values
    m = same & (ds_arr[I] == "kaggle") & (((col[I] == "train") & (col[J] == "test")) | ((col[I] == "test") & (col[J] == "train")))
    leak["P2_kaggle_neardup_pairs_across_train_test"] = int(m.sum())
    report["leakage_at_operating_threshold"] = leak
    report["figshare_patients"] = int(fig["patient"].nunique())
    report["kaggle_in_figshare_overlap"] = {k: int(v) for k, v in df[df["in_figshare_overlap"] & sel_k].groupby("class").size().items()}
    report["bdneuro_external"] = {k: int(v) for k, v in df[df["P3"] == "external"].groupby("class").size().items()}
    report["bdneuro_excluded"] = int((df["P3"] == "excluded").sum())

    # ---- write -------------------------------------------------------------
    cols = ["uid", "dataset", "path", "mask_path", "class", "patient", "group", "orig_split", "md5", "phash",
            "exact_dup_dropped", "in_figshare_overlap", "ext_overlap", "P3"] + [f"{n}_s{s}" for s in a.seeds for n in ("P0", "P1", "P2")]
    df[cols].to_csv(root / "splits.csv", index=False)
    with open(root / "leakage_report.json", "w") as f:
        json.dump(report, f, indent=2)

    md = ["# Leakage report", "", f"Operating threshold: {a.thr} bits, mode = {a.mode}", "",
          f"Counts after exact-duplicate removal: {report['counts']}  (dropped: {report['exact_dups_dropped']})", "",
          "## Sensitivity to the near-duplicate threshold", "",
          "| threshold | Kaggle test imgs with near-dup in train (of %d) | Kaggle imgs with near-dup in Figshare | BDNeuro imgs with near-dup in Figshare/Kaggle | BDNeuro cross-split pairs |" % n_test_kg,
          "|---|---|---|---|---|"]
    for k, t in enumerate(THRESHOLDS):
        md.append(f"| {t} | {sens['kaggle_test_with_neardup_in_train'][k]} | {sens['kaggle_with_neardup_in_figshare'][k]} | "
                  f"{sens['bdneuro_with_neardup_in_figshare_or_kaggle'][k]} | {sens['bdneuro_internal_cross_split_pairs'][k]} |")
    md += ["", "## Figshare: slice-level vs patient-level split (seed %d)" % s0, "", "```", json.dumps(leak, indent=2), "```", "",
           f"Figshare patients: {report['figshare_patients']}", "",
           f"Kaggle images overlapping Figshare (by class, operating thr): {report['kaggle_in_figshare_overlap']}", "",
           f"BDNeuro usable as external: {report['bdneuro_external']}; excluded: {report['bdneuro_excluded']}"]
    (root / "leakage_report.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"\nWrote {root/'splits.csv'}, leakage_report.json, leakage_report.md")


if __name__ == "__main__":
    main()
