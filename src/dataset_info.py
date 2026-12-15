"""Fact sheet for the two datasets and their frozen VGG networks.

Usage (Colab, GPU runtime, both .pt files in models/):
    python src/dataset_info.py
Writes docs/datasets.md (readable) and logs/dataset_info_<dataset>.json (all numbers).

Covers, per dataset:
  1. the data: sizes, classes, class balance, normalization, background share;
  2. the network: weights per layer, fan-in (inputs summed per output), share of all weights;
  3. how the fault-free FP16 network behaves: accuracy, per-class accuracy, most confused pairs,
     and how many test images sit near a decision boundary (small top-2 logit gap);
  4. the stored FP16 weights: sizes, how many are >= 1 (the only ones a bit-14 flip turns into
     inf directly), and how often each exponent/sign bit is 1. A flip of a bit that is 0 makes
     the weight larger, a flip of a bit that is 1 makes it smaller, so this table predicts which
     bits are dangerous.
"""
import json, os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch, torch.nn as nn

from check_cnn import load_trained
from data import ROOT, DATASETS, DATA_DIR, EVAL_BATCH, normalization, test_tensors

ARCH = "vgg"
NAMES = {"fmnist": "Fashion-MNIST", "cifar10": "CIFAR-10"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GAPS = [0.01, 0.1, 0.5]           # top-2 logit gap thresholds
FP16_MAX, FP16_MIN_NORMAL = 65504.0, 2.0 ** -14

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def layers_of(model):
    """conv1..convN and fc, in network order, with fan-in."""
    out, n = [], 0
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            n += 1
            fan_in = m.in_channels * m.kernel_size[0] * m.kernel_size[1]
            out.append((f"conv{n}", f"{name}.weight", m.weight, fan_in))
        elif isinstance(m, nn.Linear):
            out.append(("fc", f"{name}.weight", m.weight, m.in_features))
    return out


def weight_stats(w16):
    """w16: 1-D FP16 tensor of stored weights."""
    a = w16.float().abs().cpu().numpy()
    u = w16.cpu().contiguous().view(torch.int16).numpy().view(np.uint16)
    bit_one = {b: float(((u >> b) & 1).mean()) for b in range(10, 16)}
    nz = a[a > 0]
    return {
        "n": int(a.size),
        "min_abs_nonzero": float(nz.min()) if nz.size else 0.0,
        "median_abs": float(np.median(a)),
        "p99_abs": float(np.percentile(a, 99)),
        "max_abs": float(a.max()),
        "n_zero": int((a == 0).sum()),
        "n_subnormal": int(((a > 0) & (a < FP16_MIN_NORMAL)).sum()),
        "n_ge_1": int((a >= 1).sum()),
        "n_1_to_2": int(((a >= 1) & (a < 2)).sum()),   # bit 14 flip -> inf
        "n_ge_2": int((a >= 2).sum()),                 # bit 14 already 1 -> flip shrinks
        "share_bit_is_1": bit_one,                      # bits 10-15
        "log2_hist": {int(k): int(v) for k, v in zip(*np.unique(np.floor(np.log2(nz)).astype(int), return_counts=True))},
    }


@torch.no_grad()
def logits(model, X, dtype):
    return torch.cat([model(X[i:i + EVAL_BATCH].to(DEVICE, dtype)) for i in range(0, len(X), EVAL_BATCH)]).float().cpu()


def info(d):
    cls, ch, size = DATASETS[d]
    train = cls(DATA_DIR, train=True, download=True)
    test = cls(DATA_DIR, train=False, download=True)
    classes = list(train.classes)
    tr_t, te_t = np.asarray(train.targets), np.asarray(test.targets)
    raw = np.asarray(train.data, dtype=np.float32) / 255.0
    mean, std = normalization(d)

    model16, meta = load_trained(ARCH, d, torch.float16, DEVICE)
    model32, _ = load_trained(ARCH, d, torch.float32, DEVICE)
    X, y = test_tensors(d)
    out16, out32 = logits(model16, X, torch.float16), logits(model32, X, torch.float32)
    p16, p32 = out16.argmax(1), out32.argmax(1)
    yn = y.numpy()
    top2 = out16.topk(2, dim=1).values
    gap = (top2[:, 0] - top2[:, 1]).numpy()

    conf = np.zeros((10, 10), int)
    np.add.at(conf, (yn, p16.numpy()), 1)
    off = [(conf[i, j], classes[i], classes[j]) for i in range(10) for j in range(10) if i != j]
    off.sort(reverse=True)

    total_w = sum(w.numel() for *_, w, _ in layers_of(model16))
    layers = []
    for short, full, w, fan_in in layers_of(model16):
        layers.append({"layer": short, "tensor": full, "shape": list(w.shape), "fan_in": fan_in,
                       "share_of_weights": w.numel() / total_w, **weight_stats(w.detach().flatten())})
    all_w = torch.cat([w.detach().flatten() for *_, w, _ in layers_of(model16)])

    return {
        "dataset": d, "name": NAMES[d],
        "data": {
            "train_images": len(train), "test_images": len(test),
            "shape": [ch, size, size], "classes": classes,
            "train_per_class": [int((tr_t == i).sum()) for i in range(10)],
            "test_per_class": [int((te_t == i).sum()) for i in range(10)],
            "normalization": {"mean": mean, "std": std},
            "share_pixels_exactly_0": float((raw == 0).mean()),
        },
        "network": {
            "weights_sha256": meta["weights_sha256"], "parameters": meta["parameters"],
            "faultable_weights": int(total_w),
            "acc_fp32": float((p32 == y).float().mean()), "acc_fp16": float((p16 == y).float().mean()),
            "fp32_fp16_prediction_differences": int((p32 != p16).sum()),
            "per_class_acc_fp16": {classes[i]: float(conf[i, i] / conf[i].sum()) for i in range(10)},
            "top_confusions": [{"true": t, "predicted": p, "count": int(c)} for c, t, p in off[:5]],
            "max_abs_logit": float(out16.abs().max()),
            "top2_gap": {"median": float(np.median(gap)), "exactly_tied": int((gap == 0).sum()),
                         **{f"lt_{g}": int((gap < g).sum()) for g in GAPS}},
        },
        "weights_all": weight_stats(all_w),
        "weights_by_layer": layers,
    }


def pct(x):
    return f"{100 * x:.1f}%"


def section(r):
    D, N, W, L = r["data"], r["network"], r["weights_all"], r["weights_by_layer"]
    s = [f"## {r['name']}\n"]
    s.append("### Data\n")
    s.append("| | |\n|---|---|")
    s.append(f"| Images | {D['train_images']:,} train, {D['test_images']:,} test |")
    s.append(f"| Image shape | {' × '.join(map(str, D['shape']))} (channels × height × width) |")
    s.append(f"| Classes | {', '.join(D['classes'])} |")
    s.append(f"| Test images per class | {min(D['test_per_class']):,}–{max(D['test_per_class']):,}"
             + (" (balanced)" if min(D['test_per_class']) == max(D['test_per_class']) else "") + " |")
    s.append(f"| Normalization mean / std | {D['normalization']['mean']} / {D['normalization']['std']} |")
    s.append(f"| Training pixels exactly 0 (background) | {pct(D['share_pixels_exactly_0'])} |\n")

    s.append("### Network (frozen, FP16)\n")
    s.append(f"Weights file SHA-256 `{N['weights_sha256'][:16]}…`, {N['parameters']:,} parameters, "
             f"{N['faultable_weights']:,} conv + linear weights.\n")
    s.append("| Layer | Shape | Weights | Share | Fan-in (inputs per output) |\n|---|---|---|---|---|")
    for l in L:
        s.append(f"| {l['layer']} | {'×'.join(map(str, l['shape']))} | {l['n']:,} | {pct(l['share_of_weights'])} | {l['fan_in']:,} |")
    s.append("")

    s.append("### Fault-free behaviour\n")
    g = N["top2_gap"]
    s.append("| | |\n|---|---|")
    s.append(f"| Test accuracy FP32 / FP16 | {pct(N['acc_fp32'])} / {pct(N['acc_fp16'])} |")
    s.append(f"| Predictions that differ FP32 vs FP16 | {N['fp32_fp16_prediction_differences']} of {D['test_images']:,} |")
    s.append(f"| Largest output score (logit) | {N['max_abs_logit']:.1f} (FP16 max is 65,504) |")
    s.append(f"| Median gap between top two scores | {g['median']:.2f} |")
    s.append(f"| Images with top-2 gap < 0.01 / < 0.1 / < 0.5 | {g['lt_0.01']} / {g['lt_0.1']} / {g['lt_0.5']} "
             f"(exactly tied: {g['exactly_tied']}) |\n")
    s.append("Per-class FP16 accuracy: " + ", ".join(f"{k} {pct(v)}" for k, v in N["per_class_acc_fp16"].items()) + ".\n")
    s.append("Most common mistakes: " + "; ".join(f"{c['true']} → {c['predicted']} ({c['count']})" for c in N["top_confusions"]) + ".\n")

    s.append("### Stored weight values (FP16)\n")
    s.append("| Layer | Median \\|w\\| | Max \\|w\\| | \\|w\\| ≥ 1 | of which 1–2 (bit 14 → inf) | Subnormal | Zero |\n|---|---|---|---|---|---|---|")
    for l in L + [{"layer": "**all**", **W}]:
        s.append(f"| {l['layer']} | {l['median_abs']:.4f} | {l['max_abs']:.3f} | {l['n_ge_1']} | {l['n_1_to_2']} | {l['n_subnormal']} | {l['n_zero']} |")
    s.append("")
    s.append("Share of weights where each bit is **1** (flipping a 0 makes the weight larger; flipping a 1 makes it smaller):\n")
    s.append("| Layer | bit 15 (sign) | bit 14 | bit 13 | bit 12 | bit 11 | bit 10 |\n|---|---|---|---|---|---|---|")
    for l in L + [{"layer": "**all**", **W}]:
        b = l["share_bit_is_1"]
        s.append(f"| {l['layer']} | " + " | ".join(pct(b[k]) for k in [15, 14, 13, 12, 11, 10]) + " |")
    s.append("")
    s.append("Weights by size (all layers, count per power of two):\n")
    s.append("| " + " | ".join(f"2^{k}" for k in W["log2_hist"]) + " |")
    s.append("|" + "---|" * len(W["log2_hist"]))
    s.append("| " + " | ".join(f"{v:,}" for v in W["log2_hist"].values()) + " |\n")
    return "\n".join(s)


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    results = []
    for d in ["fmnist", "cifar10"]:
        r = info(d)
        json.dump(r, open(os.path.join(ROOT, "logs", f"dataset_info_{d}.json"), "w"), indent=2)
        results.append(r)
        print(f"{NAMES[d]}: done")

    a, b = results
    cmp = ["## Side by side\n", "| | Fashion-MNIST | CIFAR-10 |", "|---|---|---|"]
    rows = [
        ("Image", lambda r: f"{r['data']['shape'][0]} × {r['data']['shape'][1]} × {r['data']['shape'][2]}"),
        ("FP16 test accuracy", lambda r: pct(r["network"]["acc_fp16"])),
        ("Median top-2 gap", lambda r: f"{r['network']['top2_gap']['median']:.2f}"),
        ("Test images with gap < 0.01", lambda r: str(r["network"]["top2_gap"]["lt_0.01"])),
        ("Test images with gap < 0.1", lambda r: str(r["network"]["top2_gap"]["lt_0.1"])),
        ("Median \\|w\\|", lambda r: f"{r['weights_all']['median_abs']:.4f}"),
        ("Max \\|w\\|", lambda r: f"{r['weights_all']['max_abs']:.3f}"),
        ("Weights with \\|w\\| ≥ 1", lambda r: f"{r['weights_all']['n_ge_1']} of {r['weights_all']['n']:,}"),
        ("Bit 14 is 0 (flip grows ×65,536)", lambda r: pct(1 - r["weights_all"]["share_bit_is_1"][14])),
        ("Bit 13 is 1 (flip shrinks ÷256)", lambda r: pct(r["weights_all"]["share_bit_is_1"][13])),
        ("Bit 12 is 0 (flip grows ×16)", lambda r: pct(1 - r["weights_all"]["share_bit_is_1"][12])),
    ]
    for label, f in rows:
        cmp.append(f"| {label} | {f(a)} | {f(b)} |")

    doc = ["# Datasets and trained networks: fact sheet\n",
           "Generated by `python src/dataset_info.py` from the frozen weight files (SHA-256 checked) "
           "and the torchvision test sets. All numbers are also in `logs/dataset_info_<dataset>.json`.\n",
           "\n".join(cmp), ""] + [section(r) for r in results]
    path = os.path.join(ROOT, "docs", "datasets.md")
    open(path, "w").write("\n".join(doc))
    print("Wrote", path)
