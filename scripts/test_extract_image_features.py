"""Smoke test with a fake dataset and random weights (no download): python test_extract_image_features.py"""
import os, tempfile
import sys, io, json, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(tempfile.mkdtemp())
import numpy as np
from PIL import Image as PImage
from datasets import Dataset, DatasetDict, Features, Image, Value
from modules import extract_image_features as m
 
rng = np.random.default_rng(0)
def png(shape=(256,256), mode="L"):
    b = io.BytesIO(); PImage.fromarray((rng.random(shape)*255).astype(np.uint8)).convert(mode).save(b, "PNG"); return b.getvalue()
feat = Features({"id": Value("string"), "image": Image(), "question": Value("string"), "answer": Value("string")})
def mk(n, pre):
    return Dataset.from_dict({"id":[f"MoS2-{pre}{i:04d}_1x1x1_001" for i in range(n)],
        "image":[{"bytes":png(mode="RGB" if i%3==0 else "L"),"path":None} for i in range(n)],
        "question":["q"]*n, "answer":["3.19 3.19 20 90 90 120 Mo 0 0 0.5 S 0.333 0.667 0.42 S 0.333 0.667 0.58 The miller index is (0 0 1)."]*n}, features=feat)
dd = DatasetDict(train=mk(10,"a"), test=mk(4,"b"))
 
ex = m.ImageFeatureExtractor(weights=None, device="cpu")
out = m.extract_features(dd, ex, batch_size=4, verbose=False)
assert isinstance(out, DatasetDict) and out["train"].column_names == dd["train"].column_names + ["image_features"]
ids, X = m.to_arrays(out["train"]); assert X.shape == (10, 2048) and X.dtype == np.float32 and ids == dd["train"]["id"]
# same image -> same features regardless of batch composition / decoded vs raw
single = ex.extract([dd["train"][3]["image"]])  # decoded PIL
assert np.allclose(single[0], X[3], atol=1e-4), np.abs(single[0]-X[3]).max()
# subset like split_train_by_elements: ds.select(...).to_parquet
dd["train"].select([1,5,7]).to_parquet("subset_00.parquet")
sub = m.extract_features("subset_00.parquet", ex, verbose=False)
assert np.allclose(m.to_arrays(sub)[1], X[[1,5,7]], atol=1e-4)
# plain dict and mixed image sizes
mixed = Dataset.from_dict({"id":["x","y"],"image":[{"bytes":png((256,256)),"path":None},{"bytes":png((200,200)),"path":None}]}, features=Features({"id":Value("string"),"image":Image()}))
r = m.extract_features({"s": mixed}, ex, verbose=False); assert np.asarray(r["s"]["image_features"]).shape == (2,2048)
# torch format for downstream
t = out["train"].with_format("torch", columns=["image_features"])[:4]["image_features"]; assert tuple(t.shape)==(4,2048)
# CLI on parquet subsets
dd["test"].to_parquet("test.parquet")
subprocess.run([sys.executable, os.path.join(HERE, "..", "modules", "extract_image_features.py"), "--out", "o", "--weights", "none",
    "--parquet", "subset_00.parquet", "test.parquet", "--device", "cpu"], check=True)
i2, X2 = m.load_features("o/subset_00.parquet"); assert i2 == [ids[k] for k in (1,5,7)] and X2.shape == (3,2048)
import pandas as pd; df = pd.read_parquet("o/test.parquet"); print(df.columns.tolist(), df.split.unique(), df.material_id[0])
print(json.load(open("o/meta.json"))["files"]); print("ALL OK")
