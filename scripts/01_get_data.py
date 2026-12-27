#!/usr/bin/env python3
"""
01_get_data.py  --  download, verify and catalogue the brain-tumor MRI datasets.

Colab usage
-----------
    !pip -q install h5py pillow tqdm requests kagglehub
    # 1) official downloads that need no login (Figshare):
    !python 01_get_data.py --root /content/drive/MyDrive/btumor/data --figshare
    # 2) Kaggle (needs your Kaggle API token, see README step):
    !python 01_get_data.py --root /content/drive/MyDrive/btumor/data --kaggle
    # 3) put manually downloaded sets under ROOT/bdneuro and ROOT/brisc (optional ROOT/pmram)
    # 4) verify + build manifest + exact-duplicate report:
    !python 01_get_data.py --root /content/drive/MyDrive/btumor/data --verify

Folder layout produced under ROOT
---------------------------------
    figshare/            *.mat  (3,064 files, Cheng et al.)
    kaggle_nickparvar/   Training/, Testing/  (7,023 images)
    bdneuro/             BDNeuro-MRI (manual download)
    brisc/               BRISC 2025 (optional, manual/Kaggle)
    manifest_images.csv  one row per image file (md5, size, class, split)
    manifest_figshare.csv one row per .mat (label, patient id)
"""
import argparse, csv, hashlib, os, re, shutil, sys, zipfile
from collections import Counter, defaultdict
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

FIGSHARE_FILES = [  # DOI 10.6084/m9.figshare.1512427 (CC BY 4.0)
    ("brainTumorDataPublic_1-766.zip",     "https://ndownloader.figshare.com/files/3381290"),
    ("brainTumorDataPublic_767-1532.zip",  "https://ndownloader.figshare.com/files/3381296"),
    ("brainTumorDataPublic_1533-2298.zip", "https://ndownloader.figshare.com/files/3381293"),
    ("brainTumorDataPublic_2299-3064.zip", "https://ndownloader.figshare.com/files/3381302"),
    ("cvind.mat",                          "https://ndownloader.figshare.com/files/7005344"),
    ("README_2024.txt",                    "https://ndownloader.figshare.com/files/51340418"),
]
KAGGLE_SLUG = "masoudnickparvar/brain-tumor-mri-dataset"

# Figshare label coding (from the dataset README -- re-check against README_2024.txt)
FIGSHARE_LABELS = {1: "meningioma", 2: "glioma", 3: "pituitary"}

EXPECTED = {  # sanity targets taken from the dataset pages / papers; script only WARNS on mismatch
    "figshare_mat": 3064,
    "kaggle_nickparvar": 7023,
    "bdneuro": 5941,
}


# ----------------------------------------------------------------------------- helpers
def md5_of(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def norm_class(parts):
    """Guess the class from any folder name in the path."""
    for p in reversed(parts):
        s = re.sub(r"[^a-z]", "", p.lower())
        if "glioma" in s:
            return "glioma"
        if "mening" in s:
            return "meningioma"
        if "pituit" in s:
            return "pituitary"
        if s in {"notumor", "notumour", "no", "normal", "healthy", "nontumor", "notumors"} or "notumor" in s:
            return "notumor"
    return "unknown"


def guess_split(parts):
    for p in parts:
        s = p.lower()
        if s in {"train", "training"}:
            return "train"
        if s in {"val", "valid", "validation"}:
            return "val"
        if s in {"test", "testing"}:
            return "test"
    return "none"


def download(url, dest, retries=3):
    import requests
    from tqdm import tqdm
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip] {dest.name} already present")
        return
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
            return
        except Exception as e:  # noqa
            print(f"  attempt {attempt} failed: {e}")
            if dest.exists():
                dest.unlink()
    sys.exit(f"Could not download {url}")


# ----------------------------------------------------------------------------- downloads
def get_figshare(root):
    raw = root / "figshare_raw"
    out = root / "figshare"
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    for name, url in FIGSHARE_FILES:
        print("Downloading", name)
        download(url, raw / name)
    for z in sorted(raw.glob("*.zip")):
        print("Unzipping", z.name)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(out)
    for extra in ("cvind.mat", "README_2024.txt"):
        if (raw / extra).exists():
            shutil.copy(raw / extra, out / extra)
    n = len(list(out.rglob("*.mat"))) - (1 if (out / "cvind.mat").exists() else 0)
    print(f"Figshare .mat slice files: {n} (expected {EXPECTED['figshare_mat']})")


def get_kaggle(root):
    import kagglehub  # needs KAGGLE_USERNAME / KAGGLE_KEY env vars or ~/.kaggle/kaggle.json
    p = kagglehub.dataset_download(KAGGLE_SLUG)
    dst = root / "kaggle_nickparvar"
    print("Downloaded to", p, "-> copying to", dst)
    shutil.copytree(p, dst, dirs_exist_ok=True)


# ----------------------------------------------------------------------------- verify / manifest
def read_mat(path):
    """Return (label:int, pid:str) from a Cheng .mat (v7.3/HDF5 or older)."""
    try:
        import h5py
        with h5py.File(path, "r") as f:
            d = f["cjdata"]
            label = int(d["label"][0][0])
            pid = "".join(chr(int(c)) for c in d["PID"][:].flatten())
            return label, pid
    except Exception:
        from scipy.io import loadmat
        m = loadmat(path, struct_as_record=False, squeeze_me=True)["cjdata"]
        return int(m.label), str(m.PID)


def verify(root):
    from PIL import Image
    from tqdm import tqdm

    # ---- Figshare (.mat) --------------------------------------------------
    fig_dir = root / "figshare"
    if fig_dir.exists():
        rows = []
        mats = [p for p in sorted(fig_dir.rglob("*.mat")) if p.name != "cvind.mat"]
        for p in tqdm(mats, desc="figshare .mat"):
            try:
                lab, pid = read_mat(p)
                rows.append([str(p.relative_to(root)), lab, FIGSHARE_LABELS.get(lab, "?"), pid])
            except Exception as e:
                rows.append([str(p.relative_to(root)), "ERR", str(e)[:60], ""])
        with open(root / "manifest_figshare.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["relpath", "label_code", "class", "patient_id"])
            w.writerows(rows)
        cls = Counter(r[2] for r in rows)
        pids = {r[3] for r in rows if r[3]}
        print(f"\n[figshare] files={len(rows)} (expected {EXPECTED['figshare_mat']}) classes={dict(cls)} patients={len(pids)}")
        if len(rows) != EXPECTED["figshare_mat"]:
            print("  WARNING: count differs from 3,064")
    else:
        print("[figshare] folder missing -> run with --figshare")

    # ---- image datasets ----------------------------------------------------
    manifest = []
    for ds in ["kaggle_nickparvar", "bdneuro", "brisc", "pmram"]:
        d = root / ds
        if not d.exists():
            print(f"[{ds}] folder missing (skipped)")
            continue
        files = [p for p in d.rglob("*") if p.suffix.lower() in IMG_EXT]
        for p in tqdm(files, desc=ds):
            rel = p.relative_to(root)
            parts = rel.parts[:-1]
            try:
                with Image.open(p) as im:
                    w, h = im.size
                    mode = im.mode
            except Exception:
                w = h = 0
                mode = "ERR"
            manifest.append([ds, str(rel), guess_split(parts), norm_class(parts), md5_of(p), w, h, mode])
    if manifest:
        with open(root / "manifest_images.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "relpath", "split", "class", "md5", "width", "height", "mode"])
            w.writerows(manifest)
        print("\n=== image counts (dataset / split / class) ===")
        tab = Counter((r[0], r[2], r[3]) for r in manifest)
        for k in sorted(tab):
            print(f"  {k[0]:18s} {k[1]:6s} {k[2]:11s} {tab[k]}")
        tot = Counter(r[0] for r in manifest)
        for ds, n in tot.items():
            exp = EXPECTED.get(ds)
            flag = "" if exp is None or exp == n else f"   <-- WARNING expected {exp}"
            print(f"  TOTAL {ds}: {n}{flag}")
        unk = sum(1 for r in manifest if r[3] == "unknown")
        if unk:
            print(f"  note: {unk} files have an unrecognised class folder name (check folder layout)")

        # ---- exact duplicates (byte-identical) ------------------------------
        groups = defaultdict(list)
        for r in manifest:
            groups[r[4]].append(r)
        dup_groups = [g for g in groups.values() if len(g) > 1]
        within = sum(1 for g in dup_groups if len({x[0] for x in g}) == 1)
        cross = len(dup_groups) - within
        extra = sum(len(g) - 1 for g in dup_groups)
        print(f"\n=== exact (byte-identical) duplicates ===\n  groups={len(dup_groups)}  within-dataset={within}  cross-dataset={cross}  redundant files={extra}")
        with open(root / "exact_duplicates.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["md5", "dataset", "relpath", "split", "class"])
            for g in dup_groups:
                for x in g:
                    w.writerow([x[4], x[0], x[1], x[2], x[3]])
        print("  wrote exact_duplicates.csv, manifest_images.csv")
        print("  (near-duplicates / cross-format Figshare matches are handled in the next step with perceptual hashing)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--figshare", action="store_true")
    ap.add_argument("--kaggle", action="store_true")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    if a.figshare:
        get_figshare(root)
    if a.kaggle:
        get_kaggle(root)
    if a.verify:
        verify(root)
    if not (a.figshare or a.kaggle or a.verify):
        ap.print_help()


if __name__ == "__main__":
    main()
