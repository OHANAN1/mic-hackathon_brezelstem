#!/usr/bin/env python3
"""Subset classifier v2: which sub-dataset (= which element group) does a STEM image belong to?

Same job as scripts/train_element_classifier.py, built on the same grayscale ResNet50 from
modules/extract_image_features.py, with these changes:

  * Backbone weights are selectable: ImageNet (the repo default), MicroNet (ResNet50 pretrained on
    ~110k microscopy images, https://huggingface.co/jstuckner/microscopy-resnet50-micronet), a
    checkpoint of your own, or none. RGB conv1 filters are summed into one channel, exactly like
    gray_resnet50 does.
  * Staged fine-tuning: head only for --warmup-epochs, then layer4 / layer3+4 / everything with a
    smaller learning rate. Frozen blocks keep their BatchNorm statistics. --unfreeze none caches
    the features once and trains the heads in seconds.
  * The train / val / test split is by MATERIAL (id without the "_1x1x1_001" suffix), so the
    several images of one crystal never sit on both sides of the split.
  * Subset labels are partly arbitrary. The splitter gives a structure to ONE subset, but often its
    elements fit into several. The default loss (--loss soft) spreads the target over all subsets
    that contain the structure's elements, and valid_acc counts any of them as correct.
  * An auxiliary element head (per-element presence, BCE) gives element probabilities directly.

Run from the repository root (same convention as scripts/test_*.py):

    python -m scripts.train_subset_classifier_v2 --data-dir data/subsets
    python -m scripts.train_subset_classifier_v2 --weights micronet --unfreeze layer3
    python -m scripts.train_subset_classifier_v2 --unfreeze none          # frozen features, fast

Outputs (--output-dir, default outputs/subset_classifier_v2, does not touch outputs/subset_classifier):
    best_model.pt  metadata.json  training_history.csv  confusion_matrix.csv  predictions_test.csv

Using a trained model on new images:
    from scripts.train_subset_classifier_v2 import load_classifier, predict
    model, ck = load_classifier("outputs/subset_classifier_v2/best_model.pt")
    out = predict(model, ck, df["image"].tolist())   # out["subset_probs"], out["element_probs"], ...
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

from modules.extract_image_features import (
    gray_resnet50,
    material_id,
    normalise,
    to_array,
)

BLOCKS = ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4")
UNFREEZE = {
    "none": (),
    "layer4": ("layer4",),
    "layer3": ("layer3", "layer4"),
    "all": BLOCKS,
}
ELEMENT = re.compile(r"[A-Z][a-z]?")  # same rule as element_set() in split_train_by_elements.py
MICRONET_REPO = "jstuckner/microscopy-resnet50-micronet"
MICRONET_FILE = "resnet50_micronet_weights.pth"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------- backbone
def fetch_micronet() -> str:
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(MICRONET_REPO, MICRONET_FILE)
    except Exception as err:  # offline, renamed file, missing package ...
        raise SystemExit(
            f"Could not download the MicroNet weights ({err}).\n"
            f"Get {MICRONET_FILE} from https://huggingface.co/{MICRONET_REPO} and pass its path "
            f"with --weights /path/to/{MICRONET_FILE}"
        )


def load_backbone(weights: str) -> nn.Module:
    """The repo's gray ResNet50 (2048-d output) with the requested weights.

    weights: "imagenet" (the repo default), "none" (random init), "micronet", or a path to a
             state_dict. Checkpoints with an RGB conv1 (MicroNet, torchvision, smp) get their
             three input filters summed into one channel; "module." / "encoder." / "backbone."
             key prefixes and fc.* keys are ignored.
    """
    if weights in ("imagenet", "none"):
        return gray_resnet50(None if weights == "none" else "imagenet")
    path = fetch_micronet() if weights == "micronet" else weights
    net = gray_resnet50(None)
    state = torch.load(path, map_location="cpu")
    for key in ("state_dict", "model_state_dict", "backbone", "model"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
            break
    state = {
        re.sub(r"^(module\.|encoder\.|backbone\.|net\.)+", "", k): v
        for k, v in state.items()
    }
    w = state.get("conv1.weight")
    if w is not None and w.shape[1] == 3:
        state["conv1.weight"] = w.sum(dim=1, keepdim=True)
    missing, unexpected = net.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    unexpected = [k for k in unexpected if not k.startswith("fc.")]
    if missing or unexpected:
        raise RuntimeError(
            f"{path}: weights do not match ResNet50 (missing={missing[:5]}, unexpected={unexpected[:5]})"
        )
    return net


class SubsetModel(nn.Module):
    """Gray ResNet50 -> pooled features -> subset head (+ optional element head)."""

    def __init__(self, backbone, n_subsets, n_elements=0, pooling="avg", dropout=0.2):
        super().__init__()
        self.backbone, self.pooling = backbone, pooling
        self.dim = 2048 * (2 if pooling == "avgmax" else 1)
        self.drop = nn.Dropout(dropout)
        self.subset_head = nn.Linear(self.dim, n_subsets)
        self.element_head = nn.Linear(self.dim, n_elements) if n_elements else None

    def encode(self, x):
        n = self.backbone
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        x = n.layer4(n.layer3(n.layer2(n.layer1(x))))
        f = x.mean(dim=(2, 3))
        return torch.cat([f, x.amax(dim=(2, 3))], dim=1) if self.pooling == "avgmax" else f

    def heads(self, f):
        f = self.drop(f)
        return self.subset_head(f), (
            self.element_head(f) if self.element_head is not None else None
        )

    def forward(self, x):
        return self.heads(self.encode(x))


def set_trainable(model, blocks):
    """requires_grad on for the named backbone blocks, off for the rest."""
    for name in BLOCKS:
        for p in getattr(model.backbone, name).parameters():
            p.requires_grad = name in blocks


def set_modes(model, blocks):
    """Train mode for the heads and the unfrozen blocks; frozen blocks stay in eval (BN statistics kept)."""
    model.train()
    for name in BLOCKS:
        getattr(model.backbone, name).train(name in blocks)


# ----------------------------------------------------------------------------- data
def elements_of(sample_id) -> frozenset:
    """'Hf4I4S4-8bfbfea3fb65_1x1x1_001' -> frozenset({'Hf', 'I', 'S'})"""
    return frozenset(ELEMENT.findall(str(sample_id).split("-")[0]))


def load_subsets(data_dir):
    """All subset_*.parquet files -> (DataFrame[id, image, subset], class names). File order = class index."""
    files = sorted(Path(data_dir).glob("subset_*.parquet"))
    if len(files) < 2:
        raise FileNotFoundError(f"need at least two subset_*.parquet files in {data_dir}")
    frames = []
    for k, f in enumerate(files):
        df = pd.read_parquet(f, columns=["id", "image"])
        df = df[df["image"].notna()].copy()
        df["subset"] = k
        print(f"{f.name}: {len(df)} rows")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["id"] = df["id"].astype(str)
    if df["id"].duplicated().any():
        raise ValueError("duplicate ids across subset files: every sample must be in exactly one subset")
    return df, [f.stem for f in files]


def build_targets(df, n_subsets):
    """Subset label, compatible-subset mask and element multi-hot for every row.

    compat[i, k] is True when every element of row i occurs in subset k (the union of the elements
    of all rows in k). The assigned subset is always compatible.
    """
    comps = [elements_of(i) for i in df["id"]]
    subset = df["subset"].to_numpy()
    subset_elements = [set() for _ in range(n_subsets)]
    for c, k in zip(comps, subset):
        subset_elements[k] |= c
    cache = {}
    for c in set(comps):
        cache[c] = np.array([c <= s for s in subset_elements])
    compat = np.stack([cache[c] for c in comps])
    assert compat[np.arange(len(df)), subset].all()
    elements = sorted(set().union(*comps))
    col = {e: j for j, e in enumerate(elements)}
    elem = np.zeros((len(df), len(elements)), dtype=np.float32)
    for i, c in enumerate(comps):
        for e in c:
            elem[i, col[e]] = 1.0
    return {
        "subset": subset,
        "compat": compat,
        "elem": elem,
        "elements": elements,
        "subset_elements": [sorted(s) for s in subset_elements],
    }


def split_by_material(materials, subset, val_fraction, test_fraction, seed):
    """0 = train, 1 = val, 2 = test. All images of a material go to the same split, per subset."""
    rng = np.random.default_rng(seed)
    where = {}
    for k in np.unique(subset):
        mats = np.unique(materials[subset == k])
        rng.shuffle(mats)
        n = len(mats)
        n_val, n_test = round(n * val_fraction), round(n * test_fraction)
        if n >= 3:
            n_val = max(n_val, int(val_fraction > 0))
            n_test = max(n_test, int(test_fraction > 0))
        while n_val + n_test > max(n - 1, 0):  # always keep a training material
            if n_val >= n_test and n_val > 0:
                n_val -= 1
            elif n_test > 0:
                n_test -= 1
            else:
                break
        for m in mats[:n_val]:
            where[m] = 1
        for m in mats[n_val : n_val + n_test]:
            where[m] = 2
        for m in mats[n_val + n_test :]:
            where[m] = 0
    return np.array([where[m] for m in materials])


def augment_image(x, mode):
    """Flips (and, for 'd4', 90-degree turns). The elements in a crystal do not depend on orientation."""
    if random.random() < 0.5:
        x = x[:, ::-1]
    if random.random() < 0.5:
        x = x[::-1, :]
    if mode == "d4" and x.shape[0] == x.shape[1]:
        x = np.rot90(x, k=random.randrange(4))
    return np.ascontiguousarray(x)


class STEMImages(Dataset):
    """Images are normalised with the repo's `normalise` (per-image percentile scaling + ImageNet statistics)."""

    def __init__(self, images, y, compat, elem, augment="none"):
        self.images, self.augment = images, augment
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.compat = torch.as_tensor(compat, dtype=torch.bool)
        self.elem = torch.as_tensor(elem, dtype=torch.float32)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        x = np.asarray(normalise(to_array(self.images[i])), dtype=np.float32)
        if x.ndim != 2:
            raise ValueError(f"expected a 2D grayscale image, got shape {x.shape}")
        if self.augment != "none":
            x = augment_image(x, self.augment)
        return torch.from_numpy(x).unsqueeze(0), self.y[i], self.compat[i], self.elem[i]


# ----------------------------------------------------------------------------- losses and metrics
def soft_subset_loss(logits, compat):
    """Cross-entropy against a target spread evenly over all compatible subsets."""
    q = compat.float() / compat.float().sum(dim=1, keepdim=True)
    return -(q * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def total_loss(logits, elem_logits, y, compat, elem, args):
    if args.loss == "soft":
        loss = soft_subset_loss(logits, compat)
    else:
        loss = F.cross_entropy(logits, y, label_smoothing=args.label_smoothing)
    if elem_logits is not None:
        loss = loss + args.element_weight * F.binary_cross_entropy_with_logits(elem_logits, elem)
    return loss


def compute_metrics(logits, elem_logits, y, compat, elem, subset_elem_matrix):
    """acc: predicted subset == assigned subset (what the old script reports).
    valid_acc: predicted subset contains all elements of the structure (the metric that matters).
    pool_precision: share of the predicted subset's elements that are really in the structure (tightness).
    """
    logits = logits.float()
    y, compat = torch.as_tensor(y), torch.as_tensor(compat)
    pred = logits.argmax(dim=1)
    pooled = torch.as_tensor(subset_elem_matrix)[pred]  # (N, E) elements of the predicted subset
    elem_t = torch.as_tensor(elem)
    hit = (pooled * elem_t).sum(dim=1)
    m = {
        "loss_ce": F.cross_entropy(logits, y).item(),
        "loss_soft": soft_subset_loss(logits, compat).item(),
        "acc": (pred == y).float().mean().item(),
        "valid_acc": compat.gather(1, pred[:, None]).float().mean().item(),
        "pool_precision": (hit / pooled.sum(dim=1).clamp(min=1)).mean().item(),
    }
    if elem_logits is not None:
        p = (elem_logits.float() > 0).float()  # sigmoid > 0.5
        tp, fp, fn = (p * elem_t).sum(), (p * (1 - elem_t)).sum(), ((1 - p) * elem_t).sum()
        m["elem_f1"] = (2 * tp / (2 * tp + fp + fn).clamp(min=1)).item()
        m["elem_exact"] = (p == elem_t).all(dim=1).float().mean().item()
    return m


# ----------------------------------------------------------------------------- training
def make_loader(ds, batch_size, shuffle, num_workers):
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=shuffle and len(ds) > batch_size,
        persistent_workers=num_workers > 0,
    )


@torch.no_grad()
def cache_features(model, ds, batch_size, device, num_workers):
    model.eval()
    loader = make_loader(ds, batch_size, False, num_workers)
    return torch.cat([model.encode(x.to(device)).float().cpu() for x, *_ in loader])


@torch.no_grad()
def predict_loader(forward, loader, device, amp=False):
    logits, elogits = [], []
    for x, *_ in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out, eout = forward(x.to(device))
        logits.append(out.float().cpu())
        if eout is not None:
            elogits.append(eout.float().cpu())
    return torch.cat(logits), (torch.cat(elogits) if elogits else None)


def train_epoch(forward, loader, optimizer, scheduler, device, args, amp):
    total, n = 0.0, 0
    for x, y, compat, elem in loader:
        x, y, compat, elem = (t.to(device) for t in (x, y, compat, elem))
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits, elogits = forward(x)
        loss = total_loss(
            logits.float(), None if elogits is None else elogits.float(), y, compat, elem, args
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Predict the sub-dataset (element group) of a STEM image.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir", default="data/subsets", help="folder with subset_*.parquet")
    p.add_argument("--output-dir", default="outputs/subset_classifier_v2")
    p.add_argument("--weights", default="imagenet",
                   help="imagenet | micronet | none | path to a state_dict (RGB or 1-channel conv1)")
    p.add_argument("--unfreeze", choices=list(UNFREEZE), default="layer4",
                   help="backbone blocks that are fine-tuned; 'none' = frozen backbone, features cached")
    p.add_argument("--warmup-epochs", type=int, default=2, help="epochs with the backbone frozen first")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate of the heads")
    p.add_argument("--backbone-lr", type=float, default=1e-4, help="learning rate of unfrozen backbone blocks")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--pooling", choices=["avg", "avgmax"], default="avg")
    p.add_argument("--loss", choices=["soft", "ce"], default="soft",
                   help="soft: target spread over all compatible subsets; ce: assigned subset only (old behaviour)")
    p.add_argument("--label-smoothing", type=float, default=0.0, help="only for --loss ce")
    p.add_argument("--element-weight", type=float, default=0.5, help="weight of the element head loss; 0 = no head")
    p.add_argument("--augment", choices=["none", "flip", "d4"], default="flip")
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--test-fraction", type=float, default=0.15)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None,
                   help="bfloat16 autocast (default: on for CUDA GPUs that support it)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}")

    # ---- data ------------------------------------------------------------------------------
    df, class_names = load_subsets(args.data_dir)
    K = len(class_names)
    T = build_targets(df, K)
    E = len(T["elements"])
    n_compat = T["compat"].sum(axis=1)
    print(f"{len(df)} images, {K} subsets, {E} elements")
    print(f"{(n_compat > 1).mean():.1%} of the images fit into more than one subset "
          f"(mean {n_compat.mean():.2f} compatible subsets per image)")
    print(f"valid_acc of a constant prediction (best single subset): {T['compat'].mean(axis=0).max():.1%}, "
          f"of a random one: {T['compat'].mean():.1%}")

    materials = df["id"].map(material_id).to_numpy()
    split = split_by_material(materials, T["subset"], args.val_fraction, args.test_fraction, args.seed)
    idx = {name: np.flatnonzero(split == s) for s, name in enumerate(["train", "val", "test"])}
    for name, ix in idx.items():
        print(f"{name}: {len(ix)} images, {len(set(materials[ix]))} materials")
    if len(idx["train"]) == 0 or len(idx["val"]) == 0:
        raise SystemExit("too few materials for a train/val split; lower --val-fraction/--test-fraction")
    assert not (set(materials[idx["train"]]) & set(materials[idx["val"]])), "material leaked into val"

    images = df["image"].tolist()
    use_elem = args.element_weight > 0
    elem_all = T["elem"] if use_elem else np.zeros((len(df), 0), dtype=np.float32)
    subset_elem_matrix = np.zeros((K, E), dtype=np.float32)
    for k, els in enumerate(T["subset_elements"]):
        for e in els:
            subset_elem_matrix[k, T["elements"].index(e)] = 1.0

    def image_ds(name, augment):
        ix = idx[name]
        return STEMImages([images[i] for i in ix], T["subset"][ix], T["compat"][ix], elem_all[ix], augment)

    # ---- model -----------------------------------------------------------------------------
    cached = args.unfreeze == "none"
    model = SubsetModel(
        load_backbone(args.weights), K, E if use_elem else 0, args.pooling, args.dropout
    ).to(device)
    amp = (
        args.amp
        if args.amp is not None
        else (device.type == "cuda" and torch.cuda.is_bf16_supported())
    ) and not cached
    if cached:
        print("frozen backbone: caching features once (no augmentation, no fine-tuning)")
        sets = {}
        for name in ("train", "val", "test"):
            if len(idx[name]):
                base = image_ds(name, "none")
                feats = cache_features(model, base, args.batch_size, device, args.num_workers)
                sets[name] = TensorDataset(feats, base.y, base.compat, base.elem)
        forward = model.heads
    else:
        sets = {n: image_ds(n, args.augment if n == "train" else "none") for n in idx if len(idx[n])}
        forward = model
    loaders = {n: make_loader(d, args.batch_size, n == "train", args.num_workers) for n, d in sets.items()}

    heads = [p for h in (model.subset_head, model.element_head) if h is not None for p in h.parameters()]
    groups = [{"params": heads, "lr": args.lr}]
    if not cached:
        groups.append({"params": list(model.backbone.parameters()), "lr": args.backbone_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(loaders["train"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: 0.5 * (1 + np.cos(np.pi * min(s, total_steps) / total_steps))
    )

    # ---- training --------------------------------------------------------------------------
    history, best, best_key = [], None, None
    ckpt_path = out_dir / "best_model.pt"
    for epoch in range(1, args.epochs + 1):
        blocks = () if cached or epoch <= args.warmup_epochs else UNFREEZE[args.unfreeze]
        if cached:
            model.train()
        else:
            set_trainable(model, blocks)
            set_modes(model, blocks)
        train_loss = train_epoch(forward, loaders["train"], optimizer, scheduler, device, args, amp)

        model.eval()
        v_logits, v_elogits = predict_loader(forward, loaders["val"], device, amp)
        ix = idx["val"]
        val = compute_metrics(v_logits, v_elogits, T["subset"][ix], T["compat"][ix],
                              T["elem"][ix], subset_elem_matrix)
        stage = "cached" if cached else ("head" if not blocks else "+".join(blocks))
        history.append({"epoch": epoch, "stage": stage, "train_loss": train_loss,
                        **{f"val_{k}": v for k, v in val.items()}})
        print(f"epoch {epoch:3d}/{args.epochs} [{stage:>13}] train_loss {train_loss:.4f} | "
              f"val acc {val['acc']:.3f}  valid_acc {val['valid_acc']:.3f}  "
              f"pool_precision {val['pool_precision']:.3f}"
              + (f"  elem_f1 {val['elem_f1']:.3f}" if "elem_f1" in val else ""))
        key = (val["valid_acc"], -val["loss_soft"])
        if best_key is None or key > best_key:
            best_key, best = key, {"epoch": epoch, "val": val}
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "n_classes": K,
                "elements": T["elements"] if use_elem else [],
                "subset_elements": T["subset_elements"],
                "config": {"pooling": args.pooling, "dropout": args.dropout, "weights": args.weights,
                           "unfreeze": args.unfreeze, "loss": args.loss},
            }, ckpt_path)
    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)

    # ---- final evaluation on the held-out materials, with the best-validation weights -------
    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state_dict"])
    model.eval()
    final_name = "test" if "test" in loaders else "val"
    ix = idx[final_name]
    logits, elogits = predict_loader(forward, loaders[final_name], device, amp)
    final = compute_metrics(logits, elogits, T["subset"][ix], T["compat"][ix], T["elem"][ix], subset_elem_matrix)
    confusion = np.zeros((K, K), dtype=np.int64)
    pred = logits.argmax(dim=1).numpy()
    np.add.at(confusion, (T["subset"][ix], pred), 1)
    pd.DataFrame(confusion, index=class_names, columns=class_names).to_csv(out_dir / "confusion_matrix.csv")
    probs = logits.softmax(dim=1)
    table = pd.DataFrame({
        "id": df["id"].to_numpy()[ix],
        "subset_true": [class_names[k] for k in T["subset"][ix]],
        "subset_pred": [class_names[k] for k in pred],
        "subset_prob": probs.max(dim=1).values.numpy(),
        "valid": T["compat"][ix][np.arange(len(ix)), pred],
        "elements_true": [" ".join(sorted(elements_of(i))) for i in df["id"].to_numpy()[ix]],
    })
    if elogits is not None:
        table["elements_pred"] = [
            " ".join(e for e, on in zip(T["elements"], row) if on) for row in (elogits > 0).numpy()
        ]
    table.to_csv(out_dir / f"predictions_{final_name}.csv", index=False)

    meta = {
        "class_to_index": {n: i for i, n in enumerate(class_names)},
        "n_classes": K,
        "elements": T["elements"],
        "subset_elements": dict(zip(class_names, T["subset_elements"])),
        "images_fit_in_several_subsets": float((n_compat > 1).mean()),
        "best_epoch": best["epoch"],
        "val_metrics_at_best_epoch": best["val"],
        f"{final_name}_metrics": final,
        "args": vars(args),
    }
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nbest epoch {best['epoch']}; {final_name} (held-out materials): "
          + "  ".join(f"{k} {v:.3f}" for k, v in final.items() if not k.startswith("loss")))
    print(f"results in {out_dir}")
    return meta


# ----------------------------------------------------------------------------- using a trained model
def load_classifier(path, device=None):
    """(model, checkpoint dict) from a best_model.pt written by this script."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ck = torch.load(path, map_location="cpu")
    cfg = ck["config"]
    model = SubsetModel(gray_resnet50(None), ck["n_classes"], len(ck["elements"]), cfg["pooling"], 0.0)
    model.load_state_dict(ck["model_state_dict"])
    return model.to(device).eval(), ck


@torch.no_grad()
def predict(model, ck, images, batch_size=32):
    """images: dataset image entries (anything `to_array` accepts).

    Returns subset_probs (N, K), element_probs (N, E) or None, plus the class / element names.
    The elements of a crystal can be read from element_probs, or from subset_probs through
    ck["subset_elements"] (a crystal must lie inside the predicted subset's elements).
    """
    device = next(model.parameters()).device
    sp, ep = [], []
    for i in range(0, len(images), batch_size):
        arrays = [normalise(to_array(im)) for im in images[i : i + batch_size]]
        x = torch.from_numpy(np.stack(arrays)[:, None]).float().to(device)
        logits, elogits = model(x)
        sp.append(logits.softmax(dim=1).cpu())
        if elogits is not None:
            ep.append(elogits.sigmoid().cpu())
    return {
        "subset_probs": torch.cat(sp).numpy(),
        "element_probs": torch.cat(ep).numpy() if ep else None,
        "subset_names": ck["class_names"],
        "elements": ck["elements"],
    }


if __name__ == "__main__":
    main()
