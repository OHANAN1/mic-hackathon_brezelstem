"""Turn the STEM images of knc6/microscopygpt-c2db-stem into feature vectors.
 
Called from other files (e.g. main.py) through `main(...)`:
 
    from modules import extract_image_features
 
    train_df = extract_image_features.main(train_df)              # pandas DataFrame in, DataFrame out
    subsets  = extract_image_features.main(subsets)               # list / dict of DataFrames (the
                                                                  # split_train_by_elements subsets)
    data     = extract_image_features.main({"train": tr, "test": te}, out_dir="out/image_features")
 
The input is what the rest of the pipeline passes around: a pandas DataFrame with the HF
columns (`id`, `image`, `answer`, ...), or a list / dict of them. HF `Dataset` /
`DatasetDict` objects work too. The result has the same type, rows and columns, plus one
column `image_features` (np.float32 array of length 2048 per row), so it can be joined on
`id` with the atomic features (flow_matching.py). With `out_dir` every frame is also written
as <name>.parquet (without the image bytes) plus meta.json.
 
Extractor: ResNet50 with ImageNet weights, adapted to 1-channel STEM images
  * conv1's RGB filters are summed into one input channel
  * per-image intensity scaling: 0.5-99.5 percentile -> [0, 1], then (x - 0.449) / 0.226
  * native resolution (256 x 256, no resize), so the pixel size in Angstrom is kept
  * global average pool after layer4 -> 2048-d. No dimensionality reduction.
`weights=None` gives random weights (tests without download).
"""
from __future__ import annotations
 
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
 
 
def _extract_frame(df, extractor, batch_size, image_column, column, verbose, name):
    """pandas DataFrame -> copy with `column` (one float32 array per row)."""
    if image_column not in df.columns:
        raise KeyError(f"{name}: no column {image_column!r} (columns: {list(df.columns)})")
    feats = np.zeros((len(df), extractor.dim), dtype=np.float32)
    images = df[image_column].tolist()
    t0 = time.time()
    for i in range(0, len(images), batch_size):
        feats[i:i + batch_size] = extractor.extract(images[i:i + batch_size])
        if verbose:
            print(f"\r{name}: {min(i + batch_size, len(images))}/{len(images)}  {time.time() - t0:.0f}s",
                  end="", flush=True)
    if verbose:
        print()
    out = df.copy()
    out[column] = list(feats)
    return out
 
 
def extract_features(data, extractor: ImageFeatureExtractor | None = None, *, batch_size: int = 32,
                     image_column: str = "image", column: str = FEATURE_COLUMN, verbose: bool = True,
                     name: str = "data"):
    """Add a float32 `column` with the image features to every row.
 
    data: a pandas DataFrame, a datasets.Dataset, a parquet path, or a list / tuple / dict
          (also DatasetDict) of those. Returns the same structure, rows in the same order.
    """
    import pandas as pd
 
    extractor = extractor or ImageFeatureExtractor()
    kw = dict(extractor=extractor, batch_size=batch_size, image_column=image_column,
              column=column, verbose=verbose)
    if isinstance(data, pd.DataFrame):
        return _extract_frame(data, name=name, **kw)
    if isinstance(data, (str, Path)):
        return _extract_frame(pd.read_parquet(data), name=Path(data).stem, **kw)
    if isinstance(data, dict):   # also DatasetDict
        out = {k: extract_features(v, name=str(k), **kw) for k, v in data.items()}
        if type(data) is not dict:
            from datasets import DatasetDict
            return DatasetDict(out)
        return out
    if isinstance(data, (list, tuple)):
        return type(data)(extract_features(d, name=f"{name}[{i}]", **kw) for i, d in enumerate(data))
    try:
        from datasets import Dataset
    except ImportError:
        Dataset = ()
    if isinstance(data, Dataset):
        return _extract_one(data, name=str(data.split) if data.split else name, **kw)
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
 
 
# ----------------------------------------------------------------------------- entry point
def _frames(result, name="data"):
    """Flatten a main() result into {name: DataFrame} for writing."""
    import pandas as pd
    if isinstance(result, pd.DataFrame):
        return {name: result}
    if isinstance(result, dict):
        out = {}
        for k, v in result.items():
            out.update(_frames(v, str(k)))
        return out
    if isinstance(result, (list, tuple)):
        out = {}
        for i, v in enumerate(result):
            out.update(_frames(v, f"subset_{i:02d}" if name == "data" else f"{name}_{i:02d}"))
        return out
    return {name: result.to_pandas()}   # HF Dataset
 
 
def main(data, *, weights: str | None = "imagenet", layer: str = "layer4", pooling: str = "avg",
         batch_size: int = 32, device: str | None = None, image_column: str = "image",
         column: str = FEATURE_COLUMN, out_dir=None, verbose: bool = True,
         extractor: ImageFeatureExtractor | None = None):
    """Image features for the pipeline's DataFrames.
 
    data: DataFrame (HF columns id, image, answer, ...), or a list / dict of DataFrames
          (e.g. the split_train_by_elements subsets and the test frame). HF Datasets and
          parquet paths are accepted too.
    Returns the same structure with an extra column `image_features` (float32, length 2048).
    out_dir: if given, also write <name>.parquet per frame (id, material_id, answer,
          image_features; no image bytes) and meta.json. Lists are named subset_00, ...
    weights: "imagenet", None (random, for tests) or a path to a state_dict.
    """
    extractor = extractor or ImageFeatureExtractor(weights=weights, layer=layer, pooling=pooling, device=device)
    result = extract_features(data, extractor, batch_size=batch_size, image_column=image_column,
                              column=column, verbose=verbose)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        counts = {}
        for name, df in _frames(result).items():
            keep = [c for c in ("id", "answer", column) if c in df.columns]
            d = df[keep].copy()
            if "id" in d:
                d.insert(1, "material_id", [material_id(i) for i in d["id"]])
            d.to_parquet(out_dir / f"{name}.parquet")
            counts[f"{name}.parquet"] = len(d)
            if verbose:
                print(f"wrote {out_dir / (name + '.parquet')}  ({len(d)} rows x {extractor.dim})")
        meta = {**extractor.settings(), "files": counts, "row_order": "same as the input", "key": "id",
                "torch": torch.__version__, "python": platform.python_version(),
                "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return result
 