#!/usr/bin/env python3
"""
00_gpu_check.py -- is PyTorch seeing your GPU (Intel Arc = 'xpu'), and how fast is it?

    py -3.12 00_gpu_check.py

Prints: torch version, which device is used, device name, and a small training-speed
benchmark (images/second, peak memory) for three of the models we plan to train.
Send the full output back.
"""
import sys, time


def pick():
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


def bench(dev, name, make, bs=32, size=224, iters=8):
    import torch
    m = make().to(dev).train()
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    lossf = torch.nn.CrossEntropyLoss()
    x = torch.randn(bs, 3, size, size, device=dev)
    y = torch.randint(0, 4, (bs,), device=dev)

    def step():
        opt.zero_grad(set_to_none=True)
        lossf(m(x), y).backward()
        opt.step()

    for _ in range(3):          # warm-up (first iterations compile kernels)
        step()
    sync(dev)
    t = time.time()
    for _ in range(iters):
        step()
    sync(dev)
    dt = time.time() - t
    ips = bs * iters / dt
    print(f"  {name:22s} batch={bs} {size}px  {ips:7.1f} img/s   peak mem {peak_mem_mb(dev):7.0f} MB")
    return ips


def main():
    try:
        import torch, torchvision
    except Exception as e:
        sys.exit(f"torch/torchvision not installed correctly: {e}")
    print("python      :", sys.version.split()[0])
    print("torch       :", torch.__version__)
    print("torchvision :", torchvision.__version__)
    dev = pick()
    print("device used :", dev)
    if dev == "xpu":
        print("device name :", torch.xpu.get_device_name(0))
    elif dev == "cuda":
        print("device name :", torch.cuda.get_device_name(0))
    else:
        print("NOTE: no GPU found by PyTorch -> running on CPU. For Intel Arc install the XPU build:")
        print("  py -3.12 -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu")
        print("  and update the Intel GPU driver.")
    from torchvision import models as M
    zoo = {
        "resnet18": lambda: M.resnet18(weights=None, num_classes=4),
        "mobilenet_v3_small": lambda: M.mobilenet_v3_small(weights=None, num_classes=4),
        "efficientnet_b0": lambda: M.efficientnet_b0(weights=None, num_classes=4),
    }
    print("\ntraining-speed benchmark (random data, FP32):")
    for n, f in zoo.items():
        try:
            bench(dev, n, f)
        except Exception as e:
            print(f"  {n:22s} FAILED: {str(e)[:150]}")
    if dev != "cpu":
        print("\ncompared with CPU (resnet18 only, small batch):")
        try:
            bench("cpu", "resnet18 (cpu)", zoo["resnet18"], bs=8, iters=2)
        except Exception as e:
            print("  cpu bench failed:", str(e)[:100])


if __name__ == "__main__":
    main()
