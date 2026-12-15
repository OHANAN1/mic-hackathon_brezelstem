
#!/usr/bin/env python3

"""
Train a CNN to classify STEM images by the subset they belong to.

Each file subset_XX.parquet defines one class:
    subset_00 -> class 0
    subset_01 -> class 1
    ...

The script uses the grayscale ResNet50 and preprocessing functions
already defined in modules/extract_image_features.py.

Run from the repository root:
    python scripts/train_subset_classifier.py

Example:
    python scripts/train_subset_classifier.py \
        --data-dir data/subsets \
        --epochs 20 \
        --batch-size 16

Optional fine-tuning of ResNet's final convolutional block:
    python scripts/train_subset_classifier.py --unfreeze-last
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# Ensure that the repository root is importable when running this file
# directly as `python scripts/train_subset_classifier.py`.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.extract_image_features import (
    gray_resnet50,
    to_array,
    normalise,
)


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------

def load_subset_data(data_dir):
    """
    Load all subset_*.parquet files.

    The filename determines the class label. No chemical information
    is used to construct the labels.
    """
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("subset_*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No subset_*.parquet files found in {data_dir}"
        )

    samples = []
    class_names = []

    for label, file in enumerate(files):
        print(f"Loading {file.name} ...")

        df = pd.read_parquet(file)

        required_columns = {"id", "image"}
        missing = required_columns - set(df.columns)

        if missing:
            raise ValueError(
                f"{file.name} is missing columns: {sorted(missing)}"
            )

        class_name = file.stem
        class_names.append(class_name)

        for _, row in df.iterrows():
            if row["image"] is None:
                continue

            samples.append({
                "id": row["id"],
                "image": row["image"],
                "label": label,
            })

        print(f"  {len(df)} rows")

    if not samples:
        raise ValueError("No usable image samples were found.")

    # The subset-generation script is expected to assign each structure
    # to exactly one subset. Check that this is indeed the case.
    ids = [sample["id"] for sample in samples]

    if len(ids) != len(set(ids)):
        raise ValueError(
            "Duplicate sample IDs found across subset files. "
            "Each sample should belong to exactly one subset."
        )

    print(f"\nLoaded {len(samples)} images from {len(files)} subsets.")

    for label, name in enumerate(class_names):
        count = sum(s["label"] == label for s in samples)
        print(f"  {name}: {count} images")

    return samples, class_names


class STEMDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]

        # Use the same image conversion and normalisation as the
        # existing feature-extraction pipeline.
        image = to_array(sample["image"])
        image = normalise(image)

        image = np.asarray(image, dtype=np.float32)

        if image.ndim != 2:
            raise ValueError(
                f"Expected a grayscale 2D image, got shape {image.shape}"
            )

        # Shape: [channels, height, width]
        image = torch.from_numpy(image).unsqueeze(0)

        label = torch.tensor(sample["label"], dtype=torch.long)

        return image, label


def collate_images(batch):
    """
    Stack images into a batch.

    Resizing is deliberately avoided to preserve the original
    image resolution and pixel scale.
    """
    images, labels = zip(*batch)

    shapes = [tuple(image.shape) for image in images]

    if len(set(shapes)) != 1:
        raise ValueError(
            "Images in a batch have different dimensions. "
            "This script preserves native image resolution and therefore "
            "requires images in each batch to have the same dimensions. "
            f"Found shapes: {shapes}"
        )

    return torch.stack(images), torch.stack(labels)


# ---------------------------------------------------------------------
# Train / validation split
# ---------------------------------------------------------------------

def stratified_split(samples, validation_fraction, seed):
    """
    Split images within each subset, preserving the subset labels.

    Classes with only one sample are kept in the training set.
    """
    rng = np.random.default_rng(seed)

    labels = np.array([s["label"] for s in samples])

    train_indices = []
    val_indices = []

    for label in np.unique(labels):
        indices = np.where(labels == label)[0]
        rng.shuffle(indices)

        if len(indices) < 2:
            train_indices.extend(indices)
            continue

        n_val = max(1, round(validation_fraction * len(indices)))
        n_val = min(n_val, len(indices) - 1)

        val_indices.extend(indices[:n_val])
        train_indices.extend(indices[n_val:])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    train_samples = [samples[i] for i in train_indices]
    val_samples = [samples[i] for i in val_indices]

    return train_samples, val_samples


# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------

class SubsetClassifier(nn.Module):
    def __init__(self, n_classes, pretrained=True, unfreeze_last=False):
        super().__init__()

        weights = "imagenet" if pretrained else None
        self.backbone = gray_resnet50(weights)

        # The existing extractor replaces ResNet's classification layer
        # with Identity, leaving a 2048-dimensional feature representation.
        n_features = 2048

        # Freeze the pretrained backbone by default.
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        # Optionally fine-tune the final ResNet block.
        if unfreeze_last:
            for parameter in self.backbone.layer4.parameters():
                parameter.requires_grad = True

        self.classifier = nn.Linear(n_features, n_classes)

    def forward(self, x):
        n = self.backbone

        x = n.conv1(x)
        x = n.bn1(x)
        x = n.relu(x)
        x = n.maxpool(x)

        x = n.layer1(x)
        x = n.layer2(x)
        x = n.layer3(x)
        x = n.layer4(x)

        # Global average pooling: [B, 2048, H, W] -> [B, 2048]
        x = x.mean(dim=(2, 3))

        return self.classifier(x)


# ---------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------

def run_epoch(model, loader, criterion, device, optimizer=None,
              unfreeze_last=False):
    training = optimizer is not None

    model.train(training)

    if training:
        # Keep the frozen backbone in evaluation mode so its
        # BatchNorm running statistics are not updated.
        if not unfreeze_last:
            model.backbone.eval()
        else:
            model.backbone.eval()
            model.backbone.layer4.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

        predictions = logits.argmax(dim=1)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size

    if total_samples == 0:
        return float("nan"), float("nan")

    return (
        total_loss / total_samples,
        total_correct / total_samples,
    )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Classify STEM images by their subset identity."
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/subsets",
        help="Directory containing subset_*.parquet files.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--backbone-learning-rate", type=float, default=1e-5)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--unfreeze-last",
        action="store_true",
        help="Fine-tune ResNet's final convolutional block (layer4).",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Do not load ImageNet pretrained weights.",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/subset_classifier",
    )

    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"\nUsing device: {device}")

    # Load samples and assign labels from the subset filenames.
    samples, class_names = load_subset_data(args.data_dir)
    n_classes = len(class_names)

    if n_classes < 2:
        raise ValueError(
            "At least two subset files are required for classification."
        )

    # Split images within each subset.
    train_samples, val_samples = stratified_split(
        samples,
        args.validation_fraction,
        args.seed,
    )

    print(f"\nTraining images:   {len(train_samples)}")
    print(f"Validation images: {len(val_samples)}")

    train_dataset = STEMDataset(train_samples)
    val_dataset = STEMDataset(val_samples)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_images,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_images,
    )

    # Initialise the classifier.
    model = SubsetClassifier(
        n_classes=n_classes,
        pretrained=not args.no_pretrained,
        unfreeze_last=args.unfreeze_last,
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    # Separate learning rates for the classification head and
    # the optionally unfrozen backbone block.
    parameter_groups = [
        {
            "params": model.classifier.parameters(),
            "lr": args.learning_rate,
        }
    ]

    if args.unfreeze_last:
        parameter_groups.append({
            "params": model.backbone.layer4.parameters(),
            "lr": args.backbone_learning_rate,
        })

    optimizer = torch.optim.AdamW(
        parameter_groups,
        weight_decay=1e-4,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save the mapping between numerical labels and subset names.
    metadata = {
        "class_to_index": {
            name: index for index, name in enumerate(class_names)
        },
        "n_classes": n_classes,
        "pretrained": not args.no_pretrained,
        "unfreeze_last": args.unfreeze_last,
    }

    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    best_val_accuracy = -1.0
    history = []

    print("\nStarting training...\n")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            unfreeze_last=args.unfreeze_last,
        )

        if len(val_dataset) > 0:
            val_loss, val_accuracy = run_epoch(
                model,
                val_loader,
                criterion,
                device,
            )
        else:
            val_loss = float("nan")
            val_accuracy = float("nan")

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"Train loss: {train_loss:.4f} | "
            f"Train accuracy: {train_accuracy:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val accuracy: {val_accuracy:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        })

        # Save the checkpoint with the best validation accuracy.
        if len(val_dataset) > 0 and val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "n_classes": n_classes,
                },
                output_dir / "best_model.pt",
            )

    # Save training history.
    pd.DataFrame(history).to_csv(
        output_dir / "training_history.csv",
        index=False,
    )

    # If there was no validation set, save the final model instead.
    if len(val_dataset) == 0:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "n_classes": n_classes,
            },
            output_dir / "best_model.pt",
        )

    print("\nTraining complete.")
    print(f"Results saved in: {output_dir}")
    if len(val_dataset) > 0:
        print(f"Best validation accuracy: {best_val_accuracy:.4f}")


if __name__ == "__main__":
    main()
