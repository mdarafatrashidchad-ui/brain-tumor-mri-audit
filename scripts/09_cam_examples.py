#!/usr/bin/env python3
"""
09_cam_examples.py -- Grad-CAM examples for the paper figure (ImageNet vs random initialisation, same architecture).

Selection rule (fixed in advance, not chosen by looking at the maps):
    P1 pooled 5-fold CV test slices; for each class, among the slices that BOTH the ImageNet and the random-init model
    classify correctly, take the one whose tumour area is closest to the median tumour area of that class.
    Each slice is explained by the model of the fold in which it was a test slice (so the model never saw it).
Self-check: pointing hit, CAM energy in the tumour and p(predicted class) are recomputed and must equal the values in the
two audit_images.csv files written by 04_gradcam_audit.py.

    & $py 09_cam_examples.py --root F:\\btumor\\data --runs_imagenet F:\\btumor\\runs_cv --runs_random F:\\btumor\\runs_scratch_cv ^
          --audit_imagenet F:\\btumor\\results_cam_cv2\\audit_images.csv --audit_random F:\\btumor\\results_cam_scratch\\audit_images.csv ^
          --out F:\\btumor\\results_cam_examples
Output: cam_examples.npz (image, mask, CAMs; read by make_figures.py) and cam_examples.csv.  CPU is enough (3 slices).
"""
import argparse, importlib.util, sys
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import btcommon as B
spec = importlib.util.spec_from_file_location("audit", here / "04_gradcam_audit.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)
CLASSES = ["glioma", "meningioma", "pituitary"]


def main():
    ap = argparse.ArgumentParser()
    for k in ("root", "runs_imagenet", "runs_random", "audit_imagenet", "audit_random", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--model", default="efficientnetb0")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(a.root)
    sdf = pd.read_csv(root / "splits.csv", low_memory=False).set_index("uid")
    au = {}
    for init, f in (("imagenet", a.audit_imagenet), ("random", a.audit_random)):
        d = pd.read_csv(f)
        au[init] = d[(d["protocol"] == "P1") & (d["model"] == a.model)].set_index("uid")
    j = au["imagenet"].join(au["random"], rsuffix="_r", how="inner")
    assert len(j) == len(au["imagenet"]) == len(au["random"])
    both = j[(j["corr"] == 1) & (j["corr_r"] == 1)]
    pick = []
    for c in CLASSES:
        med = j.loc[j["cls"] == c, "area"].median()
        q = both[both["cls"] == c]
        d = (q["area"] - med).abs()
        tied = sorted(d[d == d.min()].index, key=lambda u: int(str(u).split("_")[-1]))   # ties: lowest Figshare index
        pick.append((tied[0], c, med))
    rows, arrs = [], {}
    for uid, c, med in pick:
        r = sdf.loc[uid]
        fold = int(j.loc[uid, "seed"])
        assert r[f"P1_s{fold}"] == "test"
        X = B._load_gray(root / str(r["path"]).replace("\\", "/"), 224)[None]
        from PIL import Image
        with Image.open(root / str(r["mask_path"]).replace("\\", "/")) as im:
            M = np.asarray(im.convert("L").resize((224, 224), Image.BILINEAR)) >= 128
        arrs[f"{uid}_img"], arrs[f"{uid}_mask"] = X[0], M
        for init, runs in (("imagenet", a.runs_imagenet), ("random", a.runs_random)):
            model, classes, _ = G.load_model(Path(runs) / "P1" / a.model / f"s{fold}" / "model.pt", a.device)
            cam, pr = G.gradcam(model, a.model, X, a.device)
            met = G.cam_metrics(cam[0], M)
            ref = au[init].loc[uid]
            k = int(pr[0].argmax())
            chk = dict(point=abs(met["point"] - ref["point"]), energy=abs(met["energy"] - ref["energy"]),
                       p=abs(float(pr[0, k]) - ref["p_orig"]))
            ok = chk["point"] == 0 and chk["energy"] < 1e-3 and chk["p"] < 1e-3 and classes[k] == ref["pred"]
            arrs[f"{uid}_{init}"] = cam[0].astype(np.float32)
            rows.append(dict(uid=uid, cls=c, fold=fold, area=float(M.mean()), class_median_area=med, init=init,
                             pred=classes[k], p_pred=float(pr[0, k]), point=met["point"], energy=met["energy"],
                             rm_tumour_pred=ref["rm_t_pred"], rm_tumour_correct=ref["rm_t_corr"],
                             check_vs_audit="ok" if ok else f"MISMATCH {chk}"))
            print(f"{uid:8s} {c:10s} fold {fold} {init:8s} pred {classes[k]:10s} p {pr[0, k]:.3f} "
                  f"point {met['point']:.0f} energy {met['energy']:.3f}  check: {rows[-1]['check_vs_audit']}")
    R = pd.DataFrame(rows)
    R.to_csv(out / "cam_examples.csv", index=False)
    np.savez_compressed(out / "cam_examples.npz", uids=np.array([p[0] for p in pick]), classes=np.array(CLASSES),
                        model=np.array(a.model), **arrs)
    print("done ->", out, "| all checks ok" if (R["check_vs_audit"] == "ok").all() else "| CHECK FAILED")


if __name__ == "__main__":
    main()
