#!/usr/bin/env python3
"""
12_dup_pairs.py -- (a) matched-pair list of BDNeuro and public images, and
                   (b) a random sample of flagged pairs for a visual check
                       (labeling and review procedure: Section III-B of the paper).

Uses exactly the definitions of 02_dedup_split.py: 64-bit pHash and dHash on the grayscale image, a pair is "near-duplicate"
when pHash distance <= 6 AND dHash distance <= 6 (d = max of the two), exact copies are the MD5 matches, and images that
02_dedup_split.py dropped as exact duplicates inside their own dataset are ignored.

Outputs (folder --out):
  bdneuro_matched_pairs.csv     one row per (BDNeuro image, partner in Kaggle/Figshare) pair with d <= tau.  File names, MD5 and
                                hash distances only, NO images.  This is the list to publish.
  dup_check/sheet_001.png ...   contact sheets, 8 pairs each, pairs numbered, order shuffled, left/right randomised, no distances shown
  dup_check/labels_TEMPLATE.csv fill the "label" column:  S = same image (same slice; only resize/crop/contrast/format differ)
                                                          D = different image (different slice or different subject)
                                                          U = cannot tell
  dup_check/key_DO_NOT_OPEN_before_labelling.csv   pair_id -> files, distances, bin
  hashes.npz                    cache of the recomputed hashes (re-used on a second run)

    F:\\btumor\\venv\\Scripts\\python.exe 12_dup_pairs.py --root F:\\btumor\\data --out F:\\btumor\\review --n 50
"""
import argparse, importlib.util, json, sys
from pathlib import Path, PureWindowsPath
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

TAU = 6
BINS = [("0-2", 0, 2), ("3-4", 3, 4), ("5-6", 5, 6)]


def load_dedup(script_dir):
    spec = importlib.util.spec_from_file_location("dedup", script_dir / "02_dedup_split.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def short_name(path, ds):
    parts = PureWindowsPath(path).parts
    if ds == "figshare":
        return Path(parts[-1]).stem                      # slice number of the Figshare .mat
    if ds == "kaggle":
        return "/".join(parts[1:])                       # Training/glioma/Tr-gl_0010.jpg
    return "/".join(parts[2:]) if len(parts) > 2 else "/".join(parts)   # inside the BDNeuro folder


def thumb(root, path, size):
    with Image.open(root / path) as im:
        g = im.convert("L")
        g.thumbnail((size, size))
        cell = Image.new("L", (size, size), 40)
        cell.paste(g, ((size - g.width) // 2, (size - g.height) // 2))
        return cell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scripts", default=None, help="folder with 02_dedup_split.py (default: folder of this file)")
    ap.add_argument("--n", type=int, default=50, help="sampled pairs per distance bin")
    ap.add_argument("--per_sheet", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2027)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    chk = out / "dup_check"
    chk.mkdir(exist_ok=True)
    dd = load_dedup(Path(a.scripts) if a.scripts else Path(__file__).resolve().parent)

    df = pd.read_csv(root / "splits.csv", dtype=str, keep_default_na=False)
    keep = ~df["exact_dup_dropped"].str.lower().eq("true").values
    cache = out / "hashes.npz"
    if cache.exists() and (z := np.load(cache, allow_pickle=True))["uid"].tolist() == df["uid"].tolist():
        ph, dh = z["ph"], z["dh"]
        print("hashes loaded from", cache)
    else:
        ph, dh = dd.hash_images(root, df["path"].tolist())
        np.savez(cache, uid=np.array(df["uid"].tolist(), dtype=object), ph=ph, dh=dh)
    bad = int((np.array([f"{int(x):016x}" for x in ph]) != df["phash"].values).sum())
    print(f"pHash recomputed vs splits.csv: {bad} differences (expected 0)")
    if bad:
        sys.exit("hashes do not reproduce splits.csv -- stop (different image library version?)")

    I, J, DP, DD = dd.hamming_pairs(ph, dh, TAU)
    m = (DP <= TAU) & (DD <= TAU) & keep[I] & keep[J]
    I, J, DP, DD = I[m], J[m], DP[m], DD[m]
    ds = df["dataset"].values
    sel = ((ds[I] == "bdneuro") & (ds[J] != "bdneuro")) | ((ds[J] == "bdneuro") & (ds[I] != "bdneuro"))
    I, J, DP, DD = I[sel], J[sel], DP[sel], DD[sel]
    swap = ds[I] != "bdneuro"
    bd = np.where(swap, J, I)
    ot = np.where(swap, I, J)
    d = np.maximum(DP, DD)

    rows = pd.DataFrame({
        "bdneuro_file": [short_name(df["path"][i], "bdneuro") for i in bd],
        "bdneuro_md5": df["md5"].values[bd],
        "bdneuro_class": df["class"].values[bd],
        "partner_dataset": ds[ot],
        "partner_file": [short_name(df["path"][j], ds[j]) for j in ot],
        "partner_md5": df["md5"].values[ot],
        "partner_class": df["class"].values[ot],
        "phash_dist": DP, "dhash_dist": DD, "d": d})
    rows["exact_copy_md5"] = (rows["bdneuro_md5"] == rows["partner_md5"]) & (rows["bdneuro_md5"] != "")
    rows["label_agrees"] = rows["bdneuro_class"] == rows["partner_class"]
    rows = rows.sort_values(["bdneuro_file", "d", "partner_dataset", "partner_file"]).reset_index(drop=True)
    rows.to_csv(out / "bdneuro_matched_pairs.csv", index=False)

    n_img = rows["bdneuro_file"].nunique()
    exp = None
    rep = root / "leakage_report.json"
    if rep.exists():
        exp = json.load(open(rep))["sensitivity"]["bdneuro_with_neardup_in_figshare_or_kaggle"][3]   # tau = 6
    best = rows.sort_values("d").groupby("bdneuro_file").first()
    print(f"\nmatched pairs: {len(rows)}; distinct BDNeuro images with a partner at d<={TAU}: {n_img}"
          f"{'' if exp is None else f' (leakage_report.json says {exp})'}")
    print("partner dataset (pairs):", rows["partner_dataset"].value_counts().to_dict())
    print("BDNeuro images with an exact (byte-identical) partner:", int(rows[rows['exact_copy_md5']]['bdneuro_file'].nunique()))
    print("label agreement of the closest partner:", f"{100 * (best['bdneuro_class'] == best['partner_class']).mean():.1f} %")

    # ---- random sample of non-exact pairs, one (closest) partner per BDNeuro image --------------------------------
    # images that also have a byte-identical partner are duplicates by definition, so they are left out of the sample
    has_exact = set(rows.loc[rows["exact_copy_md5"], "bdneuro_file"])
    cand = rows[~rows["bdneuro_file"].isin(has_exact)].sort_values(["d", "partner_dataset", "partner_file"])
    cand = cand.groupby("bdneuro_file", as_index=False).first()
    rng = np.random.default_rng(a.seed)
    pick = []
    for name, lo, hi in BINS:
        pool = cand[(cand["d"] >= lo) & (cand["d"] <= hi)]
        k = min(a.n, len(pool))
        s = pool.iloc[rng.choice(len(pool), k, replace=False)].copy() if k else pool.copy()
        s["bin"], s["pop_bin_n"] = name, len(pool)
        pick.append(s)
        print(f"bin d={name}: {len(pool)} BDNeuro images (non-exact), sampled {k}")
    s = pd.concat(pick).sample(frac=1, random_state=a.seed).reset_index(drop=True)
    s.insert(0, "pair_id", np.arange(1, len(s) + 1))
    s["bd_on_left"] = rng.random(len(s)) < 0.5
    # file paths for the sheets
    pmap = {short_name(p, "bdneuro"): p for p, dsn in zip(df["path"], df["dataset"]) if dsn == "bdneuro"}
    kmap = {short_name(p, "kaggle"): p for p, dsn in zip(df["path"], df["dataset"]) if dsn == "kaggle"}
    fmap = {short_name(p, "figshare"): p for p, dsn in zip(df["path"], df["dataset"]) if dsn == "figshare"}
    def ppath(r):
        return (kmap if r["partner_dataset"] == "kaggle" else fmap)[r["partner_file"]]
    s["bd_path"] = s["bdneuro_file"].map(pmap)
    s["partner_path"] = s.apply(ppath, axis=1)
    key = s[["pair_id", "bin", "d", "phash_dist", "dhash_dist", "bdneuro_file", "partner_dataset", "partner_file",
             "bdneuro_class", "partner_class", "label_agrees", "pop_bin_n"]]
    key.to_csv(chk / "key_DO_NOT_OPEN_before_labelling.csv", index=False)
    pd.DataFrame({"pair_id": s["pair_id"], "label": "", "note": ""}).to_csv(chk / "labels_TEMPLATE.csv", index=False)

    # ---- contact sheets ------------------------------------------------------------------------------------------
    T, gap, lab_h = 256, 12, 22
    cw, ch = 2 * T + gap, T + lab_h
    cols = 2
    per = a.per_sheet
    for si in range(0, len(s), per):
        part = s.iloc[si:si + per]
        rws = (len(part) + cols - 1) // cols
        sheet = Image.new("L", (cols * cw + (cols + 1) * 18, rws * ch + (rws + 1) * 10), 110)
        dr = ImageDraw.Draw(sheet)
        for q, (_, r) in enumerate(part.iterrows()):
            x = 18 + (q % cols) * (cw + 18)
            y = 10 + (q // cols) * (ch + 10)
            ims = [thumb(root, r["bd_path"], T), thumb(root, r["partner_path"], T)]
            if not r["bd_on_left"]:
                ims.reverse()
            dr.text((x, y + 4), f"#{int(r['pair_id'])}", fill=255)
            sheet.paste(ims[0], (x, y + lab_h))
            sheet.paste(ims[1], (x + T + gap, y + lab_h))
        sheet.save(chk / f"sheet_{si // per + 1:03d}.png")
    print(f"\nwrote {len(s)} pairs on {(len(s) + per - 1) // per} sheets in {chk}")
    print("Label every pair in labels_TEMPLATE.csv (S / D / U), save it as labels.csv, then run 13_dup_verify_stats.py")


if __name__ == "__main__":
    main()
