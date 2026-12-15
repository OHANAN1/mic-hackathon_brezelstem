#!/usr/bin/env python
"""Turn the STEM images of knc6/microscopygpt-c2db-stem into feature vectors.
 
Takes Hugging Face datasets as they come out of `load_dataset` or
split_train_by_elements.py (a `Dataset`, a `DatasetDict`, a dict of them, or the
subset_XX.parquet files it writes) and returns the same datasets with one extra
column, `image_features` (float32, length 2048 by default). Every other column
(`id`, `answer`, ...) and the row order stay as they are, so the features can be
joined on `id` with the atomic features of the same row (export_ase.py /
perform_fucrimodo_inversion.py) for the image -> atomic feature flow-matching step.
 
Extractor: ResNet50 with ImageNet weights, adapted to 1-channel STEM images
  * conv1's RGB filters are summed into one input channel (same result as feeding
    the gray image 3x, and fine-tunable as a true 1-channel stem)
  * per-image intensity scaling: 0.5-99.5 percentile -> [0, 1], then (x - 0.449) / 0.226
  * native resolution (256 x 256, no resize), so the pixel size in Angstrom is kept
  * global average pool after layer4 -> 2048-d. No dimensionality reduction.
 
Use from Python:
    from datasets import load_dataset
    from extract_image_features import extract_features, to_arrays
 
    ds = load_dataset("knc6/microscopygpt-c2db-stem")       # DatasetDict train/test
    ds = extract_features(ds)                                 # + column "image_features"
    ids, X = to_arrays(ds["train"])                           # list[str], (N, 2048) float32
 
    sub = Dataset.from_parquet("subsets/subset_00.parquet")   # from split_train_by_elements.py
    sub = extract_features(sub)
 
    # straight into torch, e.g. for flow matching
    ds["train"].with_format("torch", columns=["image_features"])
 
Use from the command line (writes one parquet per input, without the image bytes):
    python extract_image_features.py --out out/image_features                    # HF train + test
    python extract_image_features.py --out out/image_features \\
        --parquet subsets/subset_*.parquet                                       # subsets
    python extract_image_features.py --out out/image_features --splits test      # only test
 
Each output parquet has the columns id, material_id, split, answer, image_features;
meta.json records the extractor settings. Read back with
    df = pd.read_parquet("out/image_features/train.parquet"); X = np.stack(df.image_features)
or `load_features("out/image_features/train.parquet")` -> (ids, X).
"""
from __future__ import annotations
 
import argparse
import io
import json
import platform
import re
import time
from pathlib import Path
 
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
 
DATASET = "knc6/microscopygpt-c2db-stem"
FEATURE_COLUMN = "image_features"
IMAGENET_MEAN = float(np.mean([0.485, 0.456, 0.406]))  # 0.449
IMAGENET_STD = float(np.mean([0.229, 0.224, 0.225]))   # 0.226
LAYER_DIMS = {"layer3": 1024, "layer4": 2048, "layer3+4": 3072}
 
 
# ----------------------------------------------------------------------------- images
def to_array(image) -> np.ndarray:
    """One dataset `image` entry -> float32 2D array.
 
    Accepts a PIL image (decoded HF Image column), a HF image dict
    ({"bytes": ..., "path": ...}, e.g. from a parquet file), raw encoded bytes,
    a file path, or an array.
    """
    if isinstance(image, dict):
        image = image.get("bytes") or image.get("path")
    if isinstance(image, (bytes, bytearray)):
        image = Image.open(io.BytesIO(image))
    elif isinstance(image, (str, Path)):
        image = Image.open(image)
    if isinstance(image, Image.Image):
        if image.mode not in ("I;16", "I;16B", "I", "F"):
            image = image.convert("L")
        arr = np.asarray(image, dtype=np.float32)
    else:
        arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:  # RGB(A) array or a stray channel axis
        arr = arr.mean(axis=-1 if arr.shape[-1] in (1, 3, 4) else 0)
    return arr
 
 
def normalise(arr: np.ndarray, lo_pct: float = 0.5, hi_pct: float = 99.5) -> np.ndarray:
    """Per-image robust intensity scaling (STEM intensities have no fixed scale)."""
    lo, hi = np.percentile(arr, [lo_pct, hi_pct])
    arr = np.clip((arr - lo) / max(hi - lo, 1e-8), 0.0, 1.0)
    return (arr - IMAGENET_MEAN) / IMAGENET_STD
 
 
# ----------------------------------------------------------------------------- model
def gray_resnet50(weights: str | None = "imagenet") -> nn.Module:
    """ResNet50 with a 1-channel conv1 and no classifier.
 
    weights: "imagenet" (torchvision IMAGENET1K_V2, downloaded on first use),
             None / "none" (random init, for tests), or a path to a state_dict of
             this same 1-channel model (e.g. a fine-tuned backbone).
    """
    from torchvision.models import ResNet50_Weights, resnet50
 
    net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if weights == "imagenet" else None)
    w = net.conv1.weight.data.sum(dim=1, keepdim=True)  # (64,3,7,7) -> (64,1,7,7)
    net.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    net.conv1.weight.data.copy_(w)
    net.fc = nn.Identity()
    if weights not in (None, "none", "imagenet"):
        sd = torch.load(weights, map_location="cpu")
        sd = sd.get("backbone", sd)
        missing, unexpected = net.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not k.startswith("fc.")]
        if bad or unexpected:
            raise RuntimeError(f"weights mismatch: missing={bad[:5]} unexpected={unexpected[:5]}")
    return net
 
 
class ImageFeatureExtractor(nn.Module):
    """Gray ResNet50 -> pooled feature vector of length `.dim`."""
 
    def __init__(self, weights: str | None = "imagenet", layer: str = "layer4",
                 pooling: str = "avg", device: str | None = None):
        super().__init__()
        if layer not in LAYER_DIMS:
            raise ValueError(f"layer must be one of {list(LAYER_DIMS)}")
        if pooling not in ("avg", "avgmax", "gem"):
            raise ValueError("pooling must be avg, avgmax or gem")
        self.weights = "none" if weights is None else str(weights)
        self.net = gray_resnet50(weights)
        self.layer, self.pooling = layer, pooling
        self.dim = LAYER_DIMS[layer] * (2 if pooling == "avgmax" else 1)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.eval().to(self.device)
 
    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        if self.pooling == "avg":
            return x.mean(dim=(2, 3))
        if self.pooling == "avgmax":
            return torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)
        return x.clamp(min=1e-6).pow(3).mean(dim=(2, 3)).pow(1 / 3)  # GeM, p=3
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        f3 = n.layer3(n.layer2(n.layer1(x)))
        if self.layer == "layer3":
            return self._pool(f3)
        f4 = n.layer4(f3)
        if self.layer == "layer4":
            return self._pool(f4)
        return torch.cat([self._pool(f3), self._pool(f4)], dim=1)
 
    @torch.no_grad()
    def extract(self, images) -> np.ndarray:
        """images: a list of dataset image entries (any form `to_array` takes).
        Returns (B, dim) float32; row i belongs to images[i]."""
        arrays = [normalise(to_array(im)) for im in images]
        groups = [arrays] if len({a.shape for a in arrays}) == 1 else [[a] for a in arrays]  # mixed sizes: 1 by 1
        out = []
        for g in groups:
            x = torch.from_numpy(np.stack(g)[:, None]).float().to(self.device)
            out.append(self(x).cpu().numpy())
        return np.concatenate(out).astype(np.float32)
 
    def settings(self) -> dict:
        return {"backbone": "resnet50 (1-channel conv1 = sum of RGB filters)", "weights": self.weights,
                "layer": self.layer, "pooling": self.pooling, "feature_dim": self.dim,
                "feature_dtype": "float32", "resize": None,
                "intensity": f"per image 0.5-99.5 percentile -> [0,1], then (x-{IMAGENET_MEAN:.3f})/{IMAGENET_STD:.3f}"}
 
 
# ----------------------------------------------------------------------------- datasets
def _image_entries(ds, image_column: str):
    """Iterate the image column without decoding to PIL first (faster, keeps 16-bit)."""
    from datasets import Image as HFImage
 
    col = ds.select_columns([image_column])
    if isinstance(col.features[image_column], HFImage):
        col = col.cast_column(image_column, HFImage(decode=False))
    return col
 
 
def _extract_one(ds, extractor, batch_size, image_column, column, verbose, name):
    if image_column not in ds.column_names:
        raise KeyError(f"{name}: no column {image_column!r} (columns: {ds.column_names})")
    feats = np.zeros((len(ds), extractor.dim), dtype=np.float32)
    images = _image_entries(ds, image_column)
    t0, i = time.time(), 0
    for batch in images.iter(batch_size=batch_size):
        out = extractor.extract(batch[image_column])
        feats[i:i + len(out)] = out
        i += len(out)
        if verbose:
            print(f"\r{name}: {i}/{len(ds)}  {time.time() - t0:.0f}s", end="", flush=True)
    if verbose:
        print()
    if column in ds.column_names:
        ds = ds.remove_columns(column)
    from datasets import Sequence, Value
    return ds.add_column(column, list(feats), feature=Sequence(Value("float32"), length=extractor.dim))
 
 
def extract_features(data, extractor: ImageFeatureExtractor | None = None, *, batch_size: int = 32,
                     image_column: str = "image", column: str = FEATURE_COLUMN, verbose: bool = True):
    """Add a float32 `column` with the image features to every row.
 
    data: a datasets.Dataset, a DatasetDict / dict of Datasets (e.g. the train/test of
          load_dataset, or the subsets of split_train_by_elements.py), a parquet path,
          or a list of parquet paths. Returns the same kind of object, rows in the
          same order (a path gives a Dataset, a list of paths a dict keyed by file stem).
    extractor: reuse one ImageFeatureExtractor across calls; default = ImageNet ResNet50 layer4 avg.
    """
    from datasets import Dataset, DatasetDict
 
    extractor = extractor or ImageFeatureExtractor()
    kw = dict(extractor=extractor, batch_size=batch_size, image_column=image_column,
              column=column, verbose=verbose)
    if isinstance(data, (str, Path)):
        return _extract_one(Dataset.from_parquet(str(data)), name=Path(data).stem, **kw)
    if isinstance(data, (list, tuple)) and all(isinstance(d, (str, Path)) for d in data):
        return {Path(p).stem: _extract_one(Dataset.from_parquet(str(p)), name=Path(p).stem, **kw) for p in data}
    if isinstance(data, Dataset):
        return _extract_one(data, name=data.split and str(data.split) or "dataset", **kw)
    if isinstance(data, (DatasetDict, dict)):
        out = {k: extract_features(v, **kw) if not isinstance(v, Dataset)
               else _extract_one(v, name=str(k), **kw) for k, v in data.items()}
        return DatasetDict(out) if isinstance(data, DatasetDict) else out
    if isinstance(data, (list, tuple)):
        return [extract_features(d, **kw) for d in data]
    raise TypeError(f"cannot extract features from {type(data).__name__}")
 
 
def to_arrays(ds, column: str = FEATURE_COLUMN, id_column: str = "id") -> tuple[list[str], np.ndarray]:
    """(ids, X) of a Dataset (or DataFrame) with features: X is (N, D) float32, row i <-> ids[i]."""
    ids = [str(i) for i in ds[id_column]]
    X = np.asarray(ds.with_format("numpy", columns=[column])[column] if hasattr(ds, "with_format")
                   else np.stack(ds[column]), dtype=np.float32)
    return ids, X
 
 
def load_features(path, column: str = FEATURE_COLUMN) -> tuple[list[str], np.ndarray]:
    """(ids, X) from a parquet written by this module's command line."""
    import pandas as pd
    df = pd.read_parquet(path, columns=["id", column])
    return df["id"].astype(str).tolist(), np.stack(df[column].to_numpy()).astype(np.float32)
 
 
def material_id(sample_id: str) -> str:
    """'MoSSe-de7ac5fc6945_1x1x1_001' -> 'MoSSe-de7ac5fc6945' (same rule as export_ase.py)."""
    return re.sub(r"_\d+x\d+x\d+_\d+$", "", str(sample_id))
 
 
# ----------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parquet", type=Path, nargs="+",
                    help="parquet file(s) to process, e.g. subsets/subset_*.parquet (default: the HF dataset)")
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--splits", nargs="+", default=None, help="HF splits to process (default: all)")
    ap.add_argument("--cache-dir", default=None, help="cache_dir for datasets.load_dataset")
    ap.add_argument("--weights", default="imagenet",
                    help="'imagenet' (default), 'none' (random, for testing) or a .pt state_dict")
    ap.add_argument("--layer", default="layer4", choices=list(LAYER_DIMS))
    ap.add_argument("--pooling", default="avg", choices=["avg", "avgmax", "gem"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows of each input (smoke test)")
    a = ap.parse_args(argv)
 
    from datasets import Dataset, load_dataset
 
    if a.parquet:
        inputs = {p.stem: Dataset.from_parquet(str(p)) for p in a.parquet}
        source = [str(p) for p in a.parquet]
    else:
        ds = load_dataset(a.dataset, cache_dir=a.cache_dir)
        inputs = {k: v for k, v in ds.items() if a.splits is None or k in a.splits}
        source = a.dataset
    if a.limit:
        inputs = {k: v.select(range(min(a.limit, len(v)))) for k, v in inputs.items()}
 
    extractor = ImageFeatureExtractor(weights=None if a.weights == "none" else a.weights,
                                      layer=a.layer, pooling=a.pooling, device=a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, d in inputs.items():
        d = extract_features({name: d}, extractor, batch_size=a.batch_size)[name]
        keep = [c for c in ("id", "answer", FEATURE_COLUMN) if c in d.column_names]
        d = d.select_columns(keep)
        d = d.add_column("material_id", [material_id(i) for i in d["id"]])
        split = "test" if "test" in name.lower() else "train"
        d = d.add_column("split", [split] * len(d))
        d = d.select_columns(["id", "material_id", "split"] + [c for c in keep if c != "id"])
        d.to_parquet(str(a.out / f"{name}.parquet"))
        counts[name] = len(d)
        print(f"wrote {a.out / (name + '.parquet')}  ({len(d)} rows x {extractor.dim})")
 
    meta = {**extractor.settings(), "source": source, "files": {f"{k}.parquet": n for k, n in counts.items()},
            "row_order": "same as the input dataset", "key": "id",
            "torch": torch.__version__, "python": platform.python_version(),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2))
 
 
if __name__ == "__main__":
    main()
 