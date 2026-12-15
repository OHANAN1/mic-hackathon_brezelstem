"""
Train a transfer-learning classifier to predict the elements in a STEM image.

Uses the existing grayscale ResNet50 backbone and image preprocessing from
modules/extract_image_features.py.

Run from the repository root, after generating the element subsets:
    python -m scripts.train_element_classifier --data-dir data/subsets

The target is multi-label elemental composition, not the subset number:
each image is labelled with every element in its sample ID (e.g. MoSSe
-> Mo, S, Se).
"""

from __future__ import annotations

import argparse
import json
import re
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader

# Reuse the existing backbone and preprocessing implementation.
from modules.extract_image_features import (
    gray_resnet50,
    normalise,
    to_array,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


DATASET = "knc6/microscopygpt-c2db-stem"

FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")
MATERIAL_SUFFIX = re.compile(r"_\d+x\d+x\d+_\d+$")


def elements_from_id(sample_id: str) -> list[str]:
    """Extract unique element symbols from IDs such as MoSSe-..._1x1x1_001."""
    formula = str(sample_id).split("-", 1)[0]
    tokens = FORMULA_TOKEN.findall(formula)

    if not tokens or "".join(el + count for el, count in tokens) != formula:
        raise ValueError(
            f"Could not parse chemical formula from sample ID {sample_id!r}"
        )

    return sorted({el for el, _ in tokens})


def material_id(sample_id: str) -> str:
    """Remove the replication suffix to group variants of the same material."""
    return MATERIAL_SUFFIX.sub("", str(sample_id))


def load_subset_frames(data_dir: Path, pattern: str) -> pd.DataFrame:
    paths = sorted(data_dir.glob(pattern))

    if not paths:
        raise FileNotFoundError(
            f"No parquet files matching {pattern!r} in {data_dir}. "
            "Generate them first with scripts/split_train_by_elements.py."
        )

    frames = []

    for path in paths:
        frame = pd.read_parquet(path)

        required = {"id", "image"}
        missing = required - set(frame.columns)

        if missing:
            raise ValueError(
                f"{path} is missing required columns: {sorted(missing)}"
            )

        frame = frame[["id", "image"]].copy()
        frame["source_subset"] = path.stem
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    data = data.drop_duplicates(subset="id").reset_index(drop=True)
    data["material_id"] = data["id"].map(material_id)

    return data


def split_by_material(
    data: pd.DataFrame,
    val_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Split by material identity.

    This prevents different replicated versions of the same material
    from appearing in both training and validation sets.
    """
    groups = data["material_id"].drop_duplicates().to_numpy()

    if len(groups) < 2:
        raise ValueError(
            "Need at least two distinct material IDs for a "
            "material-level train/validation split."
        )

    rng = np.random.default_rng(seed)
    rng.shuffle(groups)

    n_val = max(1, int(round(len(groups) * val_fraction)))
    n_val = min(n_val, len(groups) - 1)

    val_groups = set(groups[:n_val])
    is_val = data["material_id"].isin(val_groups).to_numpy()

    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


class STEMElementDataset(Dataset):

    def __init__(
        self,
        frame: pd.DataFrame,
        indices: np.ndarray,
        element_to_idx: dict[str, int],
        image_size: int,
    ):
        self.frame = frame.iloc[indices].reset_index(drop=True)
        self.element_to_idx = element_to_idx
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]

        # Use the repository's existing image conversion and normalisation.
        arr = to_array(row["image"])
        arr = normalise(arr).astype(np.float32)

        image = Image.fromarray(arr, mode="F")

        if image.size != (self.image_size, self.image_size):
            image = image.resize(
                (self.image_size, self.image_size),
                resample=Image.Resampling.BILINEAR,
            )

        x = torch.from_numpy(
            np.asarray(image, dtype=np.float32)[None, ...].copy()
        )

        # Multi-hot target vector: one entry per element in the vocabulary.
        y = torch.zeros(
            len(self.element_to_idx),
            dtype=torch.float32,
        )

        for element in elements_from_id(row["id"]):
            y[self.element_to_idx[element]] = 1.0

        return x, y


class ElementClassifier(nn.Module):
    """
    Existing grayscale ResNet50 backbone + a new linear classification head.
    """

    def __init__(
        self,
        n_elements: int,
        pretrained: bool = True,
    ):
        super().__init__()

        # This is the existing backbone from modules/extract_image_features.py.
        self.backbone = gray_resnet50(
            "imagenet" if pretrained else None
        )

        # ResNet50 layer4 produces 2048-dimensional feature vectors.
        self.head = nn.Linear(2048, n_elements)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Same forward path as the existing feature extractor.
        n = self.backbone

        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        x = n.layer1(x)
        x = n.layer2(x)
        x = n.layer3(x)
        x = n.layer4(x)

        # Global average pooling.
        x = x.mean(dim=(2, 3))

        # Element logits (one output per element).
        return self.head(x)


def set_backbone_trainable(
    model: ElementClassifier,
    trainable: bool,
    unfreeze_last: bool,
):
    for parameter in model.backbone.parameters():
        parameter.requires_grad = trainable

    if not trainable and unfreeze_last:
        for parameter in model.backbone.layer4.parameters():
            parameter.requires_grad = True


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
):
    training = optimizer is not None

    model.train(training)

    if training:
        # Keep frozen BatchNorm running statistics fixed.
        model.backbone.eval()

        # If layer4 is trainable, put that stage back into training mode.
        if any(p.requires_grad for p in model.backbone.layer4.parameters()):
            model.backbone.layer4.train()

    total_loss = 0.0
    all_probs = []
    all_targets = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, targets)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * len(images)

        all_probs.append(
            torch.sigmoid(logits).detach().cpu()
        )
        all_targets.append(
            targets.detach().cpu()
        )

    probs = torch.cat(all_probs)
    targets = torch.cat(all_targets)

    predictions = probs >= 0.5
    targets_binary = targets >= 0.5

    tp = (predictions & targets_binary).sum().item()
    fp = (predictions & ~targets_binary).sum().item()
    fn = (~predictions & targets_binary).sum().item()

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    f1 = (
        2 * precision * recall
        / max(precision + recall, 1e-12)
    )

    exact_match = (
        predictions == targets_binary
    ).all(dim=1).float().mean().item()

    return {
        "loss": total_loss / len(loader.dataset),
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1,
        "exact_match": exact_match,
    }


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/subsets"),
    )
    parser.add_argument(
        "--pattern",
        default="subset_*.parquet",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/element_classifier"),
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)

    parser.add_argument(
        "--unfreeze-last",
        action="store_true",
        help="Fine-tune ResNet layer4 as well as the classifier head.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Use random backbone weights (normally not recommended).",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)

    args = parser.parse_args()

    if not 0.0 < args.val_fraction < 1.0:
        parser.error("--val-fraction must be between 0 and 1.")

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive.")

    # Reproducibility.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Load and combine the element subsets.
    data = load_subset_frames(args.data_dir, args.pattern)

    all_elements = sorted({
        el
        for sid in data["id"]
        for el in elements_from_id(sid)
    })

    element_to_idx = {
        el: i
        for i, el in enumerate(all_elements)
    }

    # Split by material, not by individual image.
    train_idx, val_idx = split_by_material(
        data,
        args.val_fraction,
        args.seed,
    )

    print(
        f"Loaded {len(data)} images from "
        f"{len(data['source_subset'].unique())} subset files."
    )

    print(
        f"Elements ({len(all_elements)}): "
        f"{', '.join(all_elements)}"
    )

    print(
        f"Train: {len(train_idx)} images / "
        f"{data.iloc[train_idx]['material_id'].nunique()} materials"
    )

    print(
        f"Val:   {len(val_idx)} images / "
        f"{data.iloc[val_idx]['material_id'].nunique()} materials"
    )

    train_ds = STEMElementDataset(
        data,
        train_idx,
        element_to_idx,
        args.image_size,
    )

    val_ds = STEMElementDataset(
        data,
        val_idx,
        element_to_idx,
        args.image_size,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    # Initialise the existing pretrained backbone.
    model = ElementClassifier(
        n_elements=len(all_elements),
        pretrained=not args.no_pretrained,
    ).to(device)

    # Freeze the backbone by default.
    set_backbone_trainable(
        model,
        trainable=args.unfreeze_last,
        unfreeze_last=args.unfreeze_last,
    )

    if args.unfreeze_last:
        for p in model.backbone.parameters():
            p.requires_grad = False

        for p in model.backbone.layer4.parameters():
            p.requires_grad = True

    # Separate learning rates for the classification head and backbone.
    head_params = list(model.head.parameters())

    backbone_params = [
        p
        for p in model.backbone.parameters()
        if p.requires_grad
    ]

    param_groups = [
        {
            "params": head_params,
            "lr": args.lr,
        }
    ]

    if backbone_params:
        param_groups.append({
            "params": backbone_params,
            "lr": args.backbone_lr,
        })

    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=args.weight_decay,
    )

    # Multi-label classification loss.
    criterion = nn.BCEWithLogitsLoss()

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_f1 = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
        )

        row = {
            "epoch": epoch,
            **{
                f"train_{k}": v
                for k, v in train_metrics.items()
            },
            **{
                f"val_{k}": v
                for k, v in val_metrics.items()
            },
        }

        history.append(row)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train loss {train_metrics['loss']:.4f} | "
            f"val loss {val_metrics['loss']:.4f} | "
            f"val micro-F1 {val_metrics['micro_f1']:.4f} | "
            f"val exact match {val_metrics['exact_match']:.4f}"
        )

        # Save the checkpoint with the best validation micro-F1.
        if val_metrics["micro_f1"] > best_f1:

            best_f1 = val_metrics["micro_f1"]

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "elements": all_elements,
                "element_to_idx": element_to_idx,
                "model": (
                    "ResNet50 grayscale (ImageNet V2 initialisation) "
                    "+ linear multi-label head"
                ),
                "image_size": args.image_size,
                "normalisation": {
                    "percentiles": [0.5, 99.5],
                    "mean": IMAGENET_MEAN,
                    "std": IMAGENET_STD,
                },
                "validation_metrics": val_metrics,
                "epoch": epoch,
            }

            torch.save(
                checkpoint,
                args.output / "best_model.pt",
            )

    # Save training history.
    pd.DataFrame(history).to_csv(
        args.output / "history.csv",
        index=False,
    )

    metadata = {
        "dataset": DATASET,
        "data_dir": str(args.data_dir),
        "subset_pattern": args.pattern,
        "elements": all_elements,
        "n_samples": len(data),
        "n_train": len(train_idx),
        "n_validation": len(val_idx),
        "seed": args.seed,
        "best_validation_micro_f1": best_f1,
    }

    (args.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    print(f"\nBest validation micro-F1: {best_f1:.4f}")
    print(
        f"Saved checkpoint to "
        f"{args.output / 'best_model.pt'}"
    )


if __name__ == "__main__":
    main()