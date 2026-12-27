"""
btcommon.py -- shared code for 03_train_eval.py and 04_gradcam_audit.py
(models, data loading/caching, augmentation, metrics).  Keep this file next to the scripts.
"""
import math, random, time
from pathlib import Path
import numpy as np
import pandas as pd

ALL_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
MODEL_NAMES = ["arch2", "arch5", "msdse", "mobilenetv3s", "efficientnetb0", "resnet18"]
PRETRAINED = {"mobilenetv3s", "efficientnetb0", "resnet18"}
IMN_MEAN, IMN_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------- device / misc
def pick_device():
    import torch
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def sync(dev):
    import torch
    if dev == "xpu":
        torch.xpu.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


def peak_mem_mb(dev):
    import torch
    try:
        if dev == "xpu":
            return torch.xpu.max_memory_allocated() / 2**20
        if dev == "cuda":
            return torch.cuda.max_memory_allocated() / 2**20
    except Exception:
        pass
    return float("nan")


def reset_peak(dev):
    import torch
    try:
        if dev == "xpu":
            torch.xpu.reset_peak_memory_stats()
        elif dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        if hasattr(torch, "xpu"):
            torch.xpu.manual_seed_all(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


# ----------------------------------------------------------------------------- models
def _nn():
    import torch.nn as nn
    return nn


def build_model(name, n_classes, img=224, pretrained=True):
    """All models take a 3-channel (grayscale replicated) img x img input and return logits."""
    import torch.nn as nn
    if name in ("arch2", "arch5"):
        # Re-implementation of the earlier-work baselines (Fig-share paper): Arch 2 = 3 conv (32/64/128) + 1 dense(128);
        # Arch 5 = 2 conv (32/64) + 1 dense(128) with LeakyReLU  (Arch 3 + LeakyReLU).
        if name == "arch2":
            chans, act = [32, 64, 128], (lambda: nn.ReLU())
        else:
            chans, act = [32, 64], (lambda: nn.LeakyReLU(0.1))
        layers, cin = [], 3
        for c in chans:
            layers += [nn.Conv2d(cin, c, 3, padding=1), act(), nn.MaxPool2d(2)]
            cin = c
        feat = nn.Sequential(*layers)
        side = img // (2 ** len(chans))
        clf = nn.Sequential(nn.Flatten(), nn.Linear(cin * side * side, 128), act(), nn.Linear(128, n_classes))
        return _plain()(feat, clf)
    if name == "msdse":
        return MSDSENet(n_classes)
    import torchvision.models as tvm
    if name == "resnet18":
        w = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = tvm.resnet18(weights=w)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        return m
    if name == "mobilenetv3s":
        w = tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        m = tvm.mobilenet_v3_small(weights=w)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
        return m
    if name == "efficientnetb0":
        w = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = tvm.efficientnet_b0(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
        return m
    raise ValueError(name)


def _plain():
    import torch.nn as nn

    class Plain(nn.Module):
        def __init__(self, features, classifier):
            super().__init__()
            self.features, self.classifier = features, classifier

        def forward(self, x):
            return self.classifier(self.features(x))
    return Plain


def _make_msdse():
    import torch
    import torch.nn as nn

    class SE(nn.Module):
        def __init__(self, c, r=8):
            super().__init__()
            h = max(c // r, 4)
            self.fc1, self.fc2 = nn.Conv2d(c, h, 1), nn.Conv2d(h, c, 1)

        def forward(self, x):
            s = x.mean((2, 3), keepdim=True)
            s = torch.sigmoid(self.fc2(torch.relu(self.fc1(s))))
            return x * s

    class MSDBlock(nn.Module):
        """Multi-scale depthwise block: parallel 3x3 and 5x5 depthwise convs -> concat -> 1x1 pointwise -> SE (+ residual)."""
        def __init__(self, cin, cout, stride):
            super().__init__()
            self.dw3 = nn.Sequential(nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False), nn.BatchNorm2d(cin))
            self.dw5 = nn.Sequential(nn.Conv2d(cin, cin, 5, stride, 2, groups=cin, bias=False), nn.BatchNorm2d(cin))
            self.pw = nn.Sequential(nn.Conv2d(2 * cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
            self.se = SE(cout)
            self.res = (stride == 1 and cin == cout)

        def forward(self, x):
            y = torch.relu(torch.cat([self.dw3(x), self.dw5(x)], 1))
            y = self.se(self.pw(y))
            return torch.relu(y + x) if self.res else torch.relu(y)

    class MSDSENet(nn.Module):
        def __init__(self, n_classes, width=(24, 32, 32, 64, 64, 128, 128, 192), drop=0.3):
            super().__init__()
            strides = [2, 1, 2, 1, 2, 1, 2]
            layers = [nn.Sequential(nn.Conv2d(3, width[0], 3, 2, 1, bias=False), nn.BatchNorm2d(width[0]), nn.ReLU())]
            for i, s in enumerate(strides):
                layers.append(MSDBlock(width[i], width[i + 1], s))
            self.features = nn.Sequential(*layers)
            self.drop = nn.Dropout(drop)
            self.fc = nn.Linear(width[-1], n_classes)

        def forward(self, x):
            x = self.features(x).mean((2, 3))
            return self.fc(self.drop(x))
    return MSDSENet


def MSDSENet(n_classes):
    return _make_msdse()(n_classes)


def cam_layer(model, name):
    """Last convolutional feature map used by Grad-CAM."""
    if name in ("arch2", "arch5"):
        return model.features[-2]          # last activation before the final max-pool
    if name == "resnet18":
        return model.layer4[-1]
    return model.features[-1]             # msdse, mobilenetv3s, efficientnetb0


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def gflops(model, img):
    import copy, torch
    from torch.utils.flop_counter import FlopCounterMode
    m = copy.deepcopy(model).cpu().eval()
    x = torch.randn(1, 3, img, img)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(x)
    return fc.get_total_flops() / 1e9      # counts 2 FLOPs per multiply-accumulate


def latency_ms(model, img, dev, n=30, warm=5):
    import torch
    m = model.eval()
    x = torch.randn(1, 3, img, img, device=dev)
    with torch.no_grad():
        for _ in range(warm):
            m(x)
        sync(dev)
        t = time.time()
        for _ in range(n):
            m(x)
        sync(dev)
    return (time.time() - t) / n * 1000


# ----------------------------------------------------------------------------- data
def _load_gray(path, img):
    from PIL import Image
    with Image.open(path) as im:
        g = im.convert("L").resize((img, img), Image.BILINEAR)
        return np.asarray(g, dtype=np.uint8)


def dataset_array(root, df_all, dataset, img):
    """uint8 array [N,img,img] for every row of `dataset` in splits.csv (cached in ROOT/cache)."""
    from tqdm import tqdm
    root = Path(root)
    cdir = root / "cache"
    cdir.mkdir(exist_ok=True)
    f = cdir / f"{dataset}_{img}.npz"
    d = df_all[df_all["dataset"] == dataset]
    uids = np.array(d["uid"].astype(str).tolist(), dtype=str)      # unicode array (no pickle needed)
    if f.exists():
        try:
            z = np.load(f, allow_pickle=False)
            if len(z["uids"]) == len(uids) and (z["uids"] == uids).all():
                return {u: i for i, u in enumerate(uids)}, z["arr"]
        except Exception as e:                                    # old/corrupt cache -> rebuild
            print(f"  cache {f.name} unusable ({str(e)[:50]}) -> rebuilding")
    arr = np.zeros((len(d), img, img), np.uint8)
    for i, p in enumerate(tqdm(d["path"].values, desc=f"loading {dataset}@{img}px")):
        arr[i] = _load_gray(root / p, img)
    np.savez(f, uids=uids, arr=arr)
    return {u: i for i, u in enumerate(uids)}, arr


def load_subset(root, df_all, rows, img, _cache={}):
    """Images (uint8 [n,img,img]) for the given rows of splits.csv, in order."""
    out = np.zeros((len(rows), img, img), np.uint8)
    for ds in rows["dataset"].unique():
        key = (str(root), ds, img)
        if key not in _cache:
            _cache[key] = dataset_array(root, df_all, ds, img)
        index, arr = _cache[key]
        sel = (rows["dataset"] == ds).values
        out[sel] = arr[[index[u] for u in rows.loc[sel, "uid"].astype(str)]]
    return out


def prep(xb_uint8, dev, train):
    """uint8 [B,H,W] (already on device) -> normalised float [B,3,H,W]."""
    import torch
    x = xb_uint8.float().div(255.0).unsqueeze(1)
    if train:
        x = augment(x)
    mean = torch.tensor(IMN_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMN_STD, device=x.device).view(1, 3, 1, 1)
    return (x.expand(-1, 3, -1, -1) - mean) / std


_AUG_CPU = False


def _augment(x):
    import torch
    import torch.nn.functional as F
    B, dev = x.size(0), x.device
    r = lambda lo, hi: (torch.rand(B, device=dev) * (hi - lo) + lo)
    ang, sc = r(-10, 10) * math.pi / 180, r(0.9, 1.1)
    tx, ty = r(-0.08, 0.08), r(-0.08, 0.08)
    flip = (torch.rand(B, device=dev) < 0.5).float() * -2 + 1
    cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    c, b = r(0.85, 1.15).view(B, 1, 1, 1), r(-0.05, 0.05).view(B, 1, 1, 1)
    return ((x - 0.5) * c + 0.5 + b).clamp(0, 1)


def augment(x):
    """Random flip / rotation(+-10deg) / scale(+-10%) / shift(+-8%) / contrast+brightness; on-device, CPU fallback."""
    global _AUG_CPU
    if not _AUG_CPU:
        try:
            return _augment(x)
        except Exception as e:  # e.g. an operator missing on the XPU build
            print("  [warn] on-device augmentation failed (%s) -> using CPU augmentation" % str(e)[:80])
            _AUG_CPU = True
    return _augment(x.cpu()).to(x.device)


# ----------------------------------------------------------------------------- metrics
def ece_score(prob, y, bins=15):
    conf, pred = prob.max(1), prob.argmax(1)
    acc = (pred == y).astype(float)
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def compute_metrics(prob, y, classes):
    from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef, roc_auc_score, confusion_matrix)
    pred = prob.argmax(1)
    k = len(classes)
    cm = confusion_matrix(y, pred, labels=list(range(k)))
    rec = {c: (float(cm[i, i] / cm[i].sum()) if cm[i].sum() else float("nan")) for i, c in enumerate(classes)}
    m = dict(n=int(len(y)), acc=float(accuracy_score(y, pred)),
             macro_f1=float(f1_score(y, pred, average="macro", labels=list(range(k)), zero_division=0)),
             mcc=float(matthews_corrcoef(y, pred)) if len(set(y)) > 1 else float("nan"),
             ece=ece_score(prob, y), nll=float(-np.log(np.clip(prob[np.arange(len(y)), y], 1e-8, 1)).mean()),
             recall=rec, confusion=cm.tolist())
    try:
        m["auc"] = float(roc_auc_score(y, prob, multi_class="ovr", average="macro", labels=list(range(k))))
    except Exception:
        m["auc"] = float("nan")
    return m
