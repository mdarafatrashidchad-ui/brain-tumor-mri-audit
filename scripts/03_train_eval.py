#!/usr/bin/env python3
"""
03_train_eval.py -- train + evaluate every (protocol x model x seed) run, resumable.

Quick pipeline test (1 epoch, tiny subset, all models; ~2-5 min):
    py -3.12 03_train_eval.py --root F:\\btumor\\data --smoke

Full grid (all 3 protocols x 6 models x 3 seeds; run it in the background, you can stop and restart it - finished
runs are skipped):
    py -3.12 03_train_eval.py --root F:\\btumor\\data

Subsets, e.g. only the leakage experiment (P0 vs P1) with two models:
    py -3.12 03_train_eval.py --root F:\\btumor\\data --protocols P0 P1 --models arch2 msdse --seeds 0

Protocols (see 02_dedup_split.py):
    P0  Figshare, random slice split              (3 classes)   <- the "old" protocol, leaks patients
    P1  Figshare, patient-grouped split           (3 classes)
    P2  Kaggle, near-duplicate-cluster grouped    (4 classes)
  Every model is also tested on the BDNeuro images that do NOT overlap Figshare/Kaggle (external set, 'P3').

Output (ROOT/../runs/<protocol>/<model>/s<seed>/):
    metrics.json  history.csv  pred_test.csv  pred_ext.csv  model.pt
and ROOT/../runs/summary.csv (one row per run; rebuild any time with --summarize).
FP32 everywhere (no GradScaler/AMP) -- safest on Intel Arc.
"""
import argparse, copy, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

import btcommon as B


def protocol_rows(df, proto, seed):
    if proto in ("P0", "P1"):
        d, col = df[df["dataset"] == "figshare"], f"{proto}_s{seed}"
    elif proto == "P2":
        d, col = df[(df["dataset"] == "kaggle") & (~df["exact_dup_dropped"].astype(bool))], f"P2_s{seed}"
    else:
        raise ValueError(proto)
    if col not in df.columns:
        sys.exit(f"splits.csv has no column {col} (seed {seed} not generated?)")
    return d, col


def predict(model, X, dev, bs=128):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = B.prep(X[i:i + bs], dev, train=False)
            out.append(torch.softmax(model(xb), 1).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 1), np.float32)


def run_one(a, df, proto, mname, seed, dev, outroot):
    import torch
    import torch.nn as nn
    rdir = outroot / proto / mname / f"s{seed}"
    if (rdir / "metrics.json").exists():
        print(f"[skip] {proto}/{mname}/s{seed} already done")
        return
    rdir.mkdir(parents=True, exist_ok=True)
    B.seed_all(seed)

    d, col = protocol_rows(df, proto, seed)
    classes = [c for c in B.ALL_CLASSES if c in set(d["class"])]
    cidx = {c: i for i, c in enumerate(classes)}
    parts = {s: d[d[col] == s] for s in ("train", "val", "test")}
    ext = df[(df["dataset"] == "bdneuro") & (df["P3"] == "external") & df["class"].isin(classes)]
    if a.smoke:
        parts = {s: p.sample(min(len(p), n), random_state=0) for (s, p), n in zip(parts.items(), (96, 64, 64))}
        ext = ext.sample(min(len(ext), 64), random_state=0)
    if a.no_external:
        ext = ext.iloc[:0]

    def tens(p):
        X = torch.from_numpy(B.load_subset(a.root, df, p, a.img)).to(dev)
        y = torch.tensor([cidx[c] for c in p["class"]], dtype=torch.long)
        return X, y
    Xtr, ytr = tens(parts["train"])
    Xva, yva = tens(parts["val"])
    Xte, yte = tens(parts["test"])
    Xex, yex = tens(ext) if len(ext) else (None, None)

    pre = (mname in B.PRETRAINED) and not a.no_pretrained
    model = B.build_model(mname, len(classes), a.img, pretrained=pre).to(dev)
    n_par = B.count_params(model)
    lr = a.lr or (3e-4 if pre else 1e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(a.epochs, 1))
    cnt = np.bincount(ytr.numpy(), minlength=len(classes)).astype(np.float32)
    w = torch.tensor(cnt.sum() / (len(classes) * np.maximum(cnt, 1)), device=dev)
    lossf = nn.CrossEntropyLoss(weight=w)
    N, bs = len(ytr), min(a.bs, len(ytr))
    ytr_d = ytr.to(dev)

    print(f"\n=== {proto}/{mname}/s{seed}  classes={classes}  train/val/test/ext={N}/{len(yva)}/{len(yte)}/"
          f"{0 if Xex is None else len(yex)}  params={n_par/1e6:.2f}M  pretrained={pre}  lr={lr}  device={dev}")
    from sklearn.metrics import f1_score
    best, best_f1, bad, hist = None, -1.0, 0, []
    B.reset_peak(dev)
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(N)
        tl, nb = 0.0, 0
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            idx_d = idx.to(dev)
            xb = B.prep(Xtr[idx_d], dev, train=True)
            loss = lossf(model(xb), ytr_d[idx_d])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += float(loss.detach().cpu())
            nb += 1
        sched.step()
        pv = predict(model, Xva, dev)
        f1 = float(f1_score(yva.numpy(), pv.argmax(1), average="macro", labels=list(range(len(classes))), zero_division=0))
        vl = float(-np.log(np.clip(pv[np.arange(len(yva)), yva.numpy()], 1e-8, 1)).mean())
        va = float((pv.argmax(1) == yva.numpy()).mean())
        hist.append(dict(epoch=ep, train_loss=tl / max(nb, 1), val_loss=vl, val_acc=va, val_f1=f1, sec=time.time() - t0))
        print(f"  ep{ep:02d} train_loss {tl/max(nb,1):.4f}  val_loss {vl:.4f}  val_acc {va:.4f}  val_f1 {f1:.4f}  [{time.time()-t0:.0f}s]")
        if f1 > best_f1:
            best_f1, bad = f1, 0
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                print(f"  early stop at epoch {ep}")
                break
    train_sec = time.time() - t0
    peak = B.peak_mem_mb(dev)
    model.load_state_dict(best)

    res = dict(protocol=proto, model=mname, seed=seed, classes=classes, pretrained=pre, params=n_par,
               lr=lr, epochs_run=len(hist), best_val_f1=best_f1, train_sec=train_sec, peak_mem_mb=peak,
               img=a.img, device=dev, n_train=int(N), n_val=int(len(yva)), n_test=int(len(yte)))

    def evaluate(X, y, name, uids, ytrue_names):
        pr = predict(model, X, dev)
        res[name] = B.compute_metrics(pr, y.numpy(), classes)
        p = pd.DataFrame(pr, columns=[f"p_{c}" for c in classes])
        p.insert(0, "y_true", ytrue_names)
        p.insert(0, "uid", uids)
        p.insert(2, "y_pred", [classes[i] for i in pr.argmax(1)])
        p.to_csv(rdir / f"pred_{name}.csv", index=False)
        print(f"  {name:5s}: acc {res[name]['acc']:.4f}  macroF1 {res[name]['macro_f1']:.4f}  MCC {res[name]['mcc']:.4f}  "
              f"AUC {res[name]['auc']:.4f}  ECE {res[name]['ece']:.4f}  (n={res[name]['n']})")
    evaluate(Xte, yte, "test", parts["test"]["uid"].values, parts["test"]["class"].values)
    if Xex is not None:
        evaluate(Xex, yex, "ext", ext["uid"].values, ext["class"].values)

    res["gflops"] = B.gflops(model, a.img)
    res["latency_ms_device"] = B.latency_ms(model, a.img, dev)
    try:
        res["latency_ms_cpu"] = B.latency_ms(copy.deepcopy(model).cpu(), a.img, "cpu", n=10, warm=2)
    except Exception:
        res["latency_ms_cpu"] = float("nan")
    torch.save({"state_dict": best, "classes": classes, "model": mname, "img": a.img}, rdir / "model.pt")
    pd.DataFrame(hist).to_csv(rdir / "history.csv", index=False)
    with open(rdir / "metrics.json", "w") as f:
        json.dump(res, f, indent=1)
    del model, opt, Xtr, Xva, Xte, Xex
    if dev == "xpu":
        torch.xpu.empty_cache()


def summarize(outroot):
    rows = []
    for f in sorted(Path(outroot).glob("*/*/s*/metrics.json")):
        r = json.load(open(f))
        row = dict(protocol=r["protocol"], model=r["model"], seed=r["seed"], params_M=r["params"] / 1e6,
                   gflops=r.get("gflops"), lat_dev_ms=r.get("latency_ms_device"), lat_cpu_ms=r.get("latency_ms_cpu"),
                   epochs=r["epochs_run"], train_min=r["train_sec"] / 60)
        for k in ("test", "ext"):
            if k in r:
                for m in ("acc", "macro_f1", "mcc", "auc", "ece"):
                    row[f"{k}_{m}"] = r[k][m]
                row[f"{k}_n"] = r[k]["n"]
        rows.append(row)
    if rows:
        pd.DataFrame(rows).to_csv(Path(outroot) / "summary.csv", index=False)
        print(f"wrote {Path(outroot) / 'summary.csv'} ({len(rows)} runs)")
    else:
        print("no finished runs found in", outroot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="data root (contains splits.csv)")
    ap.add_argument("--out", default=None, help="default: <root>/../runs")
    ap.add_argument("--protocols", nargs="+", default=["P0", "P1", "P2"], choices=["P0", "P1", "P2"])
    ap.add_argument("--models", nargs="+", default=B.MODEL_NAMES, choices=B.MODEL_NAMES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-3 from scratch, 3e-4 pretrained")
    ap.add_argument("--no_pretrained", action="store_true", help="random init for the torchvision models")
    ap.add_argument("--no_external", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="1 epoch, tiny subset, seed 0, protocols P1+P2 (pipeline test)")
    ap.add_argument("--summarize", action="store_true", help="only rebuild runs/summary.csv")
    a = ap.parse_args()
    a.root = Path(a.root)
    outroot = Path(a.out) if a.out else a.root.parent / ("runs_smoke" if a.smoke else "runs")
    if a.summarize:
        summarize(outroot)
        return
    if a.smoke:
        a.epochs, a.seeds, a.protocols = 1, [0], ["P1", "P2"]

    import torch
    dev = B.pick_device()
    print("python", sys.version.split()[0], "| torch", torch.__version__, "| device", dev,
          "|", (torch.xpu.get_device_name(0) if dev == "xpu" else dev))
    df = pd.read_csv(a.root / "splits.csv", keep_default_na=False)
    df["exact_dup_dropped"] = df["exact_dup_dropped"].astype(str).str.lower().eq("true")
    outroot.mkdir(parents=True, exist_ok=True)
    total = len(a.protocols) * len(a.models) * len(a.seeds)
    k = 0
    for proto in a.protocols:
        for mname in a.models:
            for seed in a.seeds:
                k += 1
                print(f"\n##### run {k}/{total}")
                try:
                    run_one(a, df, proto, mname, seed, dev, outroot)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f"!!! {proto}/{mname}/s{seed} FAILED: {e}")
                    if a.smoke:
                        continue
    summarize(outroot)


if __name__ == "__main__":
    main()
