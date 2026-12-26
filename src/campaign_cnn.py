"""Bit-flip campaign on a trained week 2 network: every bit of N sampled elements per layer.

Usage:
    python src/campaign_cnn.py vgg cifar10 run1            # 100 elements per layer (default)
    python src/campaign_cnn.py vgg cifar10 run1 --n 150    # more elements per layer
    python src/campaign_cnn.py vgg cifar10 run1 --bn       # also fault batch-norm tensors
    python src/campaign_cnn.py vgg cifar10 test --n 2      # quick pipeline test

Writes logs/campaign_<name>_<tag>.csv (one row per fault, same format as run1 and run2) and
logs/flips_<name>_<tag>.npz (for every fault, the indices of the test images whose prediction
changed and the class they changed to; format and loader in flips.py).

If the run is interrupted, run the SAME command again. Results are saved in blocks of 10
elements in logs/partial_*/, finished blocks are skipped, and the two final files are put
together at the end, so they are the same as after an uninterrupted run.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse, csv, hashlib, json, shutil, subprocess, sys, time, zlib
import numpy as np
import torch, torch.nn as nn, torchvision
from numpy.random import SeedSequence, default_rng

from check_cnn import load_trained
from data import ROOT, EVAL_BATCH, test_tensors
from faults import flip_bit, restore, fingerprint, bit_field, nbits
from flips import NONFINITE, csv_path, npz_path, pack
from seeds import MASTER, ROLE_SAMPLE, ARCH_IDS, DATA_IDS

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)

ap = argparse.ArgumentParser()
ap.add_argument("arch"); ap.add_argument("data"); ap.add_argument("tag")
ap.add_argument("--n", type=int, default=100, help="elements sampled per layer")
ap.add_argument("--bn", action="store_true", help="also fault batch-norm gamma, beta, running mean, running var")
args = ap.parse_args()
assert torch.cuda.is_available(), "Use a GPU runtime"
name = f"{args.arch}_{args.data}"
final_csv, final_npz = csv_path(name, args.tag), npz_path(name, args.tag)
if os.path.exists(final_csv):
    sys.exit(f"{final_csv} already exists. Use a new tag; finished campaigns are never overwritten.")

model, meta = load_trained(args.arch, args.data, torch.float16)   # refuses a file with the wrong SHA-256


# ---------------- Fault targets, in network order, with readable labels ----------------
def fault_targets(model, include_bn):
    targets, n_conv, n_bn = {}, 0, 0
    for mod_name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            n_conv += 1
            targets[f"conv{n_conv}"] = (f"{mod_name}.weight", m.weight)
        elif isinstance(m, nn.Linear):
            targets["fc"] = (f"{mod_name}.weight", m.weight)
        elif isinstance(m, nn.BatchNorm2d) and include_bn:
            n_bn += 1
            for short, attr in [("gamma", "weight"), ("beta", "bias"), ("mean", "running_mean"), ("var", "running_var")]:
                targets[f"bn{n_bn}.{short}"] = (f"{mod_name}.{attr}", getattr(m, attr))
    return targets


targets = fault_targets(model, args.bn)


def layer_rng(tensor_name):
    """Own sampling stream per layer: (role 5, architecture, dataset, layer). The layer key
    comes from the tensor's name, so adding or removing other targets never changes it."""
    key = (ROLE_SAMPLE, ARCH_IDS[args.arch], DATA_IDS[args.data], zlib.crc32(tensor_name.encode()))
    return default_rng(SeedSequence(MASTER, spawn_key=key))


elements = {}
for label, (tname, t) in targets.items():
    k = min(args.n, t.numel())
    elements[label] = sorted(int(i) for i in layer_rng(tname).choice(t.numel(), k, replace=False))
os.makedirs(os.path.join(ROOT, "configs"), exist_ok=True)
with open(os.path.join(ROOT, "configs", f"elements_{name}_n{args.n}{'_bn' if args.bn else ''}.json"), "w") as f:
    json.dump({label: {"tensor": targets[label][0], "numel": targets[label][1].numel(), "elements": e}
               for label, e in elements.items()}, f, indent=1)

# ---------------- Test set and fault-free (golden) run ----------------
X, y = test_tensors(args.data)
X, y = X.to("cuda", torch.float16), y.to("cuda")


@torch.no_grad()
def evaluate():
    """Outputs and predictions of all test images, and which images have inf or NaN outputs."""
    out = torch.cat([model(X[i:i + EVAL_BATCH]) for i in range(0, len(X), EVAL_BATCH)])
    return out, out.argmax(1), ~torch.isfinite(out).all(1)


golden_out, golden, _ = evaluate()
top2 = golden_out.float().topk(2, dim=1).values
gap = (top2[:, 0] - top2[:, 1]).cpu().numpy()      # small gap = borderline image
acc0 = (golden == y).float().mean().item()
print(f"{name}: golden FP16 accuracy {acc0:.4f} (recorded at training: {meta['acc_fp16']:.4f})")
if round(acc0, 4) != round(meta["acc_fp16"], 4):
    print("  NOTE: differs from the training record, probably a different GPU type. "
          "Results are still valid; both runs of this campaign must use the same GPU type.")

# ---------------- Sanity check: a flip must change the real network ----------------
label0 = [k for k in targets if k.startswith("conv")][-1]   # last conv layer
t0 = targets[label0][1]
fp = fingerprint(t0)
with torch.no_grad():
    before = model(X[:EVAL_BATCH]).clone()
    old = flip_bit(t0, 0, nbits(t0) - 2)         # top exponent bit
    after = model(X[:EVAL_BATCH]).clone()
    restore(t0, 0, old)
assert not torch.equal(before, after), "Flip did not change outputs: wrong tensor or a copy"
assert fingerprint(t0) == fp, "Restore failed in sanity check"
print(f"Sanity check passed on {label0}: flip changes outputs, restore is exact")

# ---------------- Campaign, in blocks of 10 elements (resumable) ----------------
FIELDS = ["layer", "tensor", "element", "bit", "field", "original_value", "new_value", "class", "accuracy", "changed"]
BLOCK = 10
part_dir = os.path.join(ROOT, "logs", f"partial_{name}_{args.tag}_n{args.n}{'_bn' if args.bn else ''}")
os.makedirs(part_dir, exist_ok=True)

# A resumed run must see exactly the same fault-free outputs, or the two halves cannot be combined.
session = {"golden_outputs_sha256": hashlib.sha256(golden_out.float().cpu().numpy().tobytes()).hexdigest(),
           "device": torch.cuda.get_device_name(0), "torch": torch.__version__}
session_path = os.path.join(part_dir, "session.json")
if os.path.exists(session_path):
    with open(session_path) as f:
        started = json.load(f)
    if started != session:
        sys.exit(f"STOP: this session differs from the one that started the run.\n  then: {started}\n"
                 f"  now:  {session}\nDelete {part_dir} and start again, or go back to the same GPU and versions.")
else:
    with open(session_path, "w") as f:
        json.dump(session, f)


def run_block(label, tname, t, block, fp):
    rows, images, new_preds = [], [], []
    flat = t.data.view(-1)
    for idx in block:
        orig = flat[idx].item()
        for bit in range(nbits(t)):
            old = flip_bit(t, idx, bit)
            try:
                new = flat[idx].item()
                _, preds, bad = evaluate()
            finally:
                restore(t, idx, old)
            if fingerprint(t) != fp:
                sys.exit(f"STOP: restore failed at {label}[{idx}] bit {bit}")
            finite = not bool(bad.any())
            hit = ((preds != golden) | bad).nonzero().flatten()
            hit_preds = torch.where(bad, torch.full_like(preds, NONFINITE), preds)[hit]
            images.append(hit.cpu().numpy())
            new_preds.append(hit_preds.cpu().numpy())
            changed = len(hit)
            cls = "non-finite" if not finite else ("SDC" if changed else "masked")
            rows.append({
                "layer": label, "tensor": tname, "element": idx, "bit": bit, "field": bit_field(bit, nbits(t)),
                "original_value": repr(orig), "new_value": repr(new), "class": cls,
                # argmax of NaN is arbitrary, so accuracy and changed are left blank for non-finite
                "accuracy": f"{(preds == y).float().mean().item():.4f}" if finite else "",
                "changed": changed if finite else "",
            })
    return rows, images, new_preds


def part_path(label, k):
    return os.path.join(part_dir, f"{label}_{k:04d}.npz")


blocks = [(label, k, elements[label][k:k + BLOCK]) for label in targets for k in range(0, len(elements[label]), BLOCK)]
total = sum(len(b) for _, _, b in blocks) * 16
todo = [b for b in blocks if not os.path.exists(part_path(b[0], b[1]))]
if len(todo) < len(blocks):
    print(f"Resuming: {len(blocks) - len(todo)} of {len(blocks)} blocks already done")
clean = {label: fingerprint(t) for label, (_, t) in targets.items()}
t_start = time.time()
for i, (label, k, block) in enumerate(todo, 1):
    rows, images, new_preds = run_block(label, *targets[label], block, clean[label])
    tmp = part_path(label, k) + ".tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, rows=json.dumps(rows), **pack(images, new_preds))
    os.replace(tmp, part_path(label, k))          # a block file is either complete or absent
    left = (time.time() - t_start) / i * (len(todo) - i) / 60
    print(f"{label:6s} block {len(blocks) - len(todo) + i}/{len(blocks)}   ~{left:.0f} min left", flush=True)

out, _, _ = evaluate()
assert torch.equal(out, golden_out), "Model changed during the campaign"

# ---------------- Put the blocks together ----------------
rows, images, new_preds = [], [], []
for label, k, _ in blocks:
    z = np.load(part_path(label, k))
    rows += json.loads(str(z["rows"]))
    off, img, new = z["offsets"], z["image"], z["new_pred"]
    images += [img[a:b] for a, b in zip(off[:-1], off[1:])]
    new_preds += [new[a:b] for a, b in zip(off[:-1], off[1:])]
assert len(rows) == len(images) == total
np.savez_compressed(final_npz, **pack(images, new_preds), gap=gap,
                    label=y.cpu().numpy().astype(np.int8), golden=golden.cpu().numpy().astype(np.int8))
with open(final_csv, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)


def git(*a):
    try:
        return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


with open(os.path.join(ROOT, "logs", f"campaign_{name}_{args.tag}_meta.json"), "w") as f:
    json.dump({"model": args.arch, "dataset": args.data, "tag": args.tag, "faults": total,
               "elements_per_layer": args.n, "batch_norm_targets": args.bn,
               "layers": {k: {"tensor": v[0], "numel": v[1].numel(), "sampled": len(elements[k])}
                          for k, v in targets.items()},
               "golden_acc_fp16": acc0, "golden_outputs_sha256": session["golden_outputs_sha256"], "weights_sha256": meta["weights_sha256"],
               "master_seed": MASTER, "sampling_role": ROLE_SAMPLE,
               "device": torch.cuda.get_device_name(0),
               "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__,
                            "numpy": np.__version__, "cuda": torch.version.cuda},
               "commit": git("rev-parse", "HEAD"),
               "uncommitted_changes": git("status", "--porcelain", "--", "src") != ""}, f, indent=2)
shutil.rmtree(part_dir)
print(f"Done: {total} faults in {final_csv}\n      changed images in {final_npz}")
