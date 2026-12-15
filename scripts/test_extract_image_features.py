"""Smoke test of modules/extract_image_features.py with fake DataFrames and random weights (no download).
 
Run from the repo root:  uv run python -m scripts.test_extract_image_features
"""
import io
import json
import tempfile
from pathlib import Path
 
import numpy as np
import pandas as pd
from PIL import Image as PImage
 
from modules import extract_image_features as m
 
rng = np.random.default_rng(0)
tmp = Path(tempfile.mkdtemp())
 
 
def png(shape=(256, 256), mode="L"):
    b = io.BytesIO()
    PImage.fromarray((rng.random(shape) * 255).astype(np.uint8)).convert(mode).save(b, "PNG")
    return b.getvalue()
 
 
ANSWER = "3.19 3.19 20 90 90 120 Mo 0 0 0.5 S 0.333 0.667 0.42 S 0.333 0.667 0.58 The miller index is (0 0 1)."
 
 
def frame(n, pre):
    # same shape as the HF parquet read with pandas: image = {"bytes": ..., "path": None}
    return pd.DataFrame({"id": [f"MoS2-{pre}{i:04d}_1x1x1_001" for i in range(n)],
                         "image": [{"bytes": png(mode="RGB" if i % 3 == 0 else "L"), "path": None} for i in range(n)],
                         "question": ["q"] * n, "answer": [ANSWER] * n})
 
 
train, test = frame(10, "a"), frame(4, "b")
ex = m.ImageFeatureExtractor(weights=None, device="cpu")
 
# one DataFrame in, one DataFrame out: same rows and columns + image_features
out = m.main(train, extractor=ex, batch_size=4, verbose=False)
assert isinstance(out, pd.DataFrame) and list(out.columns) == list(train.columns) + ["image_features"]
assert "image_features" not in train.columns              # input is not modified
ids, X = m.to_arrays(out)
assert X.shape == (10, 2048) and X.dtype == np.float32 and ids == train["id"].tolist()
 
# same image -> same features regardless of batch composition / raw bytes vs PIL
single = ex.extract([PImage.open(io.BytesIO(train["image"][3]["bytes"]))])
assert np.allclose(single[0], X[3], atol=1e-4), np.abs(single[0] - X[3]).max()
 
# list of subset frames (split_train_by_elements) -> list; dict -> dict; written with out_dir
subsets = [train.iloc[[1, 5, 7]].reset_index(drop=True), train.iloc[[0, 2]].reset_index(drop=True)]
res = m.main(subsets, extractor=ex, verbose=False, out_dir=tmp / "o")
assert isinstance(res, list) and len(res) == 2
assert np.allclose(m.to_arrays(res[0])[1], X[[1, 5, 7]], atol=1e-4)
both = m.main({"train": train, "test": test}, extractor=ex, verbose=False)
assert set(both) == {"train", "test"} and np.stack(both["test"]["image_features"]).shape == (4, 2048)
i2, X2 = m.load_features(tmp / "o" / "subset_00.parquet")
assert i2 == [ids[k] for k in (1, 5, 7)] and X2.shape == (3, 2048)
print(pd.read_parquet(tmp / "o" / "subset_00.parquet").columns.tolist(), json.load(open(tmp / "o" / "meta.json"))["files"])
 
# mixed image sizes, and an HF Dataset still works
mixed = pd.DataFrame({"id": ["x", "y"], "image": [{"bytes": png((256, 256)), "path": None},
                                                 {"bytes": png((200, 200)), "path": None}]})
assert np.stack(m.main(mixed, extractor=ex, verbose=False)["image_features"]).shape == (2, 2048)
try:
    from datasets import Dataset
    ds = m.main(Dataset.from_pandas(train), extractor=ex, verbose=False, batch_size=4)
    assert np.allclose(m.to_arrays(ds)[1], X, atol=1e-4)
except ImportError:
    pass
print("ALL OK")
 