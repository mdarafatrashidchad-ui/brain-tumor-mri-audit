#!/usr/bin/env python3
"""
10_env_report.py -- facts the reviewers asked for (R5-4 hardware/software, R7-2 exact Kaggle release), read-only.

Prints and writes review/env_report.md with
  * Python / OS / PyTorch / torchvision versions, the GPU name and driver as PyTorch sees them, key package versions
  * the Kaggle release actually used: image counts per split and class, a fingerprint (SHA-256 over the sorted
    "relative path | MD5" list), the version folder name(s) found in the kagglehub cache, and when the folder was created
  * the same fingerprint for BDNeuro-MRI and the Figshare counts

    F:\\btumor\\venv\\Scripts\\python.exe 10_env_report.py --root F:\\btumor\\data --out F:\\btumor\\review
"""
import argparse, datetime as dt, hashlib, os, platform, sys
from importlib import metadata
from pathlib import Path
import pandas as pd


def ver(p):
    try:
        return metadata.version(p)
    except Exception:
        return "not installed"


def fingerprint(m):
    lines = sorted(f"{r.replace(chr(92), '/')}|{h}" for r, h in zip(m["relpath"], m["md5"]))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def born(p):
    try:
        s = os.stat(p)
        t = getattr(s, "st_birthtime", s.st_ctime)
        return dt.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M")
    except Exception as e:
        return f"unknown ({e})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L = ["# Environment and data report", ""]

    L += ["## Software and hardware", "",
          f"- Python: {sys.version.split()[0]}", f"- OS: {platform.platform()}", f"- CPU: {platform.processor()}"]
    try:
        import torch, torchvision
        L += [f"- torch: {torch.__version__}", f"- torchvision: {torchvision.__version__}"]
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            L.append(f"- GPU (xpu): {torch.xpu.get_device_name(0)}")
            try:
                pr = torch.xpu.get_device_properties(0)
                for k in ("driver_version", "total_memory", "max_compute_units", "gpu_eu_count", "version"):
                    if hasattr(pr, k):
                        v = getattr(pr, k)
                        L.append(f"  - {k}: {v / 2**20:.0f} MiB" if k == "total_memory" else f"  - {k}: {v}")
            except Exception as e:
                L.append(f"  - properties unavailable: {e}")
        elif torch.cuda.is_available():
            L.append(f"- GPU (cuda): {torch.cuda.get_device_name(0)}")
        else:
            L.append("- GPU: none visible to PyTorch (run this with the same python.exe that trains the models)")
    except Exception as e:
        L.append(f"- torch import failed: {e}")
    L += ["- packages: " + ", ".join(f"{p} {ver(p)}" for p in
          ("numpy", "pandas", "scikit-learn", "scipy", "pillow", "ImageHash", "h5py", "kagglehub", "tqdm"))]

    man = pd.read_csv(root / "manifest_images.csv", dtype=str, keep_default_na=False)
    L += ["", "## Kaggle release used (masoudnickparvar/brain-tumor-mri-dataset)", ""]
    k = man[man["dataset"] == "kaggle_nickparvar"]
    L += [f"- total images: {len(k)}", "- per split and class:", ""]
    tab = k.groupby(["split", "class"]).size().unstack(fill_value=0)
    L += ["```", tab.to_string(), "```", "", f"- fingerprint (SHA-256 of sorted 'path|md5'): `{fingerprint(k)}`",
          f"- local folder created: {born(root / 'kaggle_nickparvar')}",
          f"- manifest file written: {born(root / 'manifest_images.csv')}"]
    homes = [Path(os.environ.get("KAGGLEHUB_CACHE", "")) if os.environ.get("KAGGLEHUB_CACHE") else None,
             Path.home() / ".cache" / "kagglehub"]
    found = []
    for h in filter(None, homes):
        vd = h / "datasets" / "masoudnickparvar" / "brain-tumor-mri-dataset" / "versions"
        if vd.exists():
            found += [f"{c.name} (created {born(c)})" for c in sorted(vd.iterdir())]
    L.append("- kagglehub cache version folder(s): " + ("; ".join(found) if found else
             "none found. Open the dataset page on Kaggle > Data > Versions, or the Download button's version number."))

    b = man[man["dataset"] == "bdneuro"]
    L += ["", "## BDNeuro-MRI", "", f"- files: {len(b)}; by class: {b['class'].value_counts().to_dict()}",
          f"- fingerprint: `{fingerprint(b)}`", f"- local folder created: {born(root / 'bdneuro')}"]
    mf = root / "manifest_figshare.csv"
    if mf.exists():
        f = pd.read_csv(mf, dtype=str, keep_default_na=False)
        L += ["", "## Figshare", "", f"- .mat slices: {len(f)}; patients: {f['patient_id'].nunique()}; classes: {f['class'].value_counts().to_dict()}"]
    txt = "\n".join(L) + "\n"
    (out / "env_report.md").write_text(txt, encoding="utf-8")
    print(txt)
    print("wrote", out / "env_report.md")


if __name__ == "__main__":
    main()
