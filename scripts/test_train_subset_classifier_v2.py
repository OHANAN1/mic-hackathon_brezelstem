"""Smoke test of scripts/train_subset_classifier_v2.py with fake subsets and random weights (no download).

Run from the repo root:  python -m scripts.test_train_subset_classifier_v2
"""

import io
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image as PImage
from torchvision.models import resnet50

from scripts import train_subset_classifier_v2 as m

rng = np.random.default_rng(0)
tmp = Path(tempfile.mkdtemp())

# --- fake subsets: three overlapping element groups, 2-element structures -----------------
Z = {"Mo": 42, "W": 74, "S": 16, "Se": 34, "Te": 52, "Cl": 17, "Br": 35, "I": 53}
GROUPS = [["Mo", "W", "S", "Se"], ["S", "Se", "Te", "Cl"], ["Cl", "Br", "I", "Mo"]]
SIZE = 64


def stem_png(a, b):
    """Two sublattices, brightness ~ Z^1.7 (like the simulated dark-field images)."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    img = np.zeros((SIZE, SIZE), np.float32)
    for off, z in ((4, Z[a]), (12, Z[b])):
        for cy in range(off, SIZE, 16):
            for cx in range(off, SIZE, 16):
                img += z**1.7 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 8.0)
    img = np.roll(img, rng.integers(0, 16, 2), axis=(0, 1)) * rng.uniform(0.7, 1.3)
    img += rng.normal(0, 0.03 * img.max(), img.shape)
    arr = (np.clip(img / img.max(), 0, 1) * 255).astype(np.uint8)
    buf = io.BytesIO()
    PImage.fromarray(arr).save(buf, "PNG")
    return {"bytes": buf.getvalue(), "path": None}


def make_subsets(out, n_materials):
    pairs = {tuple(sorted(p)) for g in GROUPS for p in zip(*np.triu_indices(4, 1)) for p in [(g[p[0]], g[p[1]])]}
    rows = [[] for _ in GROUPS]
    for a, b in sorted(pairs):
        ok = [k for k, g in enumerate(GROUPS) if a in g and b in g]
        k = int(rng.choice(ok))  # one subset per composition, like the splitter
        for _ in range(n_materials):
            h = f"{rng.integers(1 << 47):012x}"
            for r in (1, 2):  # two images per material
                rows[k].append({"id": f"{a}2{b}4-{h}_1x1x1_{r:03d}", "image": stem_png(a, b),
                                "question": "q", "answer": "a"})
    out.mkdir(parents=True, exist_ok=True)
    for k, r in enumerate(rows):
        pd.DataFrame(r).to_parquet(out / f"subset_{k:02d}.parquet")


make_subsets(tmp / "subsets", n_materials=4)

# --- data helpers ---------------------------------------------------------------------------
df, names = m.load_subsets(tmp / "subsets")
T = m.build_targets(df, len(names))
n_compat = T["compat"].sum(axis=1)
assert names == ["subset_00", "subset_01", "subset_02"]
assert T["compat"][np.arange(len(df)), T["subset"]].all()  # assigned subset is always compatible
assert (n_compat > 1).any() and (n_compat == 1).any()  # both ambiguous and unambiguous rows exist
assert m.elements_of("Hf4I4S4-8bfbfea3fb65_1x1x1_001") == {"Hf", "I", "S"}
assert m.elements_of("MoSSe-de7ac5fc6945_1x1x1_001") == {"Mo", "S", "Se"}

mats = df["id"].map(m.material_id).to_numpy()
split = m.split_by_material(mats, T["subset"], 0.2, 0.2, seed=1)
groups = [set(mats[split == s]) for s in (0, 1, 2)]
assert all(groups) and not (groups[0] & groups[1]) and not (groups[0] & groups[2]) and not (groups[1] & groups[2])
for k in range(len(names)):  # every subset has training material
    assert ((split == 0) & (T["subset"] == k)).any()

# --- loss -----------------------------------------------------------------------------------
logits = torch.randn(5, 3)
onehot = torch.eye(3, dtype=torch.bool)[[0, 1, 2, 0, 1]]
assert torch.allclose(m.soft_subset_loss(logits, onehot), F.cross_entropy(logits, torch.tensor([0, 1, 2, 0, 1])), atol=1e-6)
two = torch.tensor([[True, True, False]])
assert abs(m.soft_subset_loss(torch.zeros(1, 3), two).item() - np.log(3)) < 1e-6

# --- backbone loading: RGB checkpoint with prefixes and an fc layer -> gray ResNet50 -------------
rgb = resnet50(weights=None)
ckpt = tmp / "rgb_resnet50.pth"
torch.save({"state_dict": {"module." + k: v for k, v in rgb.state_dict().items()}}, ckpt)
net = m.load_backbone(str(ckpt))
assert net.conv1.weight.shape == (64, 1, 7, 7)
assert torch.allclose(net.conv1.weight, rgb.conv1.weight.sum(1, keepdim=True))
assert torch.allclose(net.layer3[0].conv1.weight, rgb.layer3[0].conv1.weight)
bad = {k: v for k, v in rgb.state_dict().items() if not k.startswith("layer4.2")}
torch.save(bad, tmp / "bad.pth")
try:
    m.load_backbone(str(tmp / "bad.pth"))
    raise SystemExit("incomplete checkpoint should have been rejected")
except RuntimeError:
    pass

# --- frozen blocks keep their BatchNorm statistics ----------------------------------------------
model = m.SubsetModel(m.load_backbone("none"), 3, 8)
m.set_trainable(model, ("layer4",))
m.set_modes(model, ("layer4",))
assert not model.backbone.layer3.training and model.backbone.layer4.training
assert not any(p.requires_grad for p in model.backbone.layer3.parameters())
before3 = model.backbone.layer3[0].bn1.running_mean.clone()
before4 = model.backbone.layer4[0].bn1.running_mean.clone()
model(torch.randn(4, 1, SIZE, SIZE))
assert torch.equal(before3, model.backbone.layer3[0].bn1.running_mean)
assert not torch.equal(before4, model.backbone.layer4[0].bn1.running_mean)

# --- end to end: cached features, staged fine-tuning, old-style loss ------------------------------
common = ["--data-dir", str(tmp / "subsets"), "--weights", "none", "--batch-size", "16",
          "--val-fraction", "0.25", "--test-fraction", "0.25"]
out1 = tmp / "run_cached"
meta = m.main(common + ["--output-dir", str(out1), "--unfreeze", "none", "--epochs", "3"])
for f in ("best_model.pt", "metadata.json", "training_history.csv", "confusion_matrix.csv", "predictions_test.csv"):
    assert (out1 / f).exists(), f
t = meta["test_metrics"]
assert t["valid_acc"] >= t["acc"] and 0 <= t["pool_precision"] <= 1 and "elem_f1" in t
assert json.load(open(out1 / "metadata.json"))["n_classes"] == 3
assert (pd.read_csv(out1 / "training_history.csv")["stage"] == "cached").all()

out2 = tmp / "run_staged"
m.main(common + ["--output-dir", str(out2), "--unfreeze", "layer4", "--warmup-epochs", "1", "--epochs", "2"])
stages = pd.read_csv(out2 / "training_history.csv")["stage"].tolist()
assert stages == ["head", "layer4"], stages

out3 = tmp / "run_ce"
m.main(common + ["--output-dir", str(out3), "--unfreeze", "layer3", "--warmup-epochs", "0", "--epochs", "1",
                 "--loss", "ce", "--element-weight", "0", "--pooling", "avgmax", "--augment", "d4"])
assert "elem_f1" not in json.load(open(out3 / "metadata.json"))["test_metrics"]

# --- a trained model predicts on new images, same answer as during evaluation ----------------------
model, ck = m.load_classifier(out2 / "best_model.pt", device="cpu")
pred = pd.read_csv(out2 / "predictions_test.csv")
rows = df.set_index("id").loc[pred["id"]]
out = m.predict(model, ck, rows["image"].tolist(), batch_size=8)
assert out["subset_probs"].shape == (len(pred), 3) and np.allclose(out["subset_probs"].sum(1), 1, atol=1e-4)
assert out["element_probs"].shape == (len(pred), len(ck["elements"]))
assert [out["subset_names"][i] for i in out["subset_probs"].argmax(1)] == pred["subset_pred"].tolist()
print("ALL OK", {k: round(v, 3) for k, v in t.items() if not k.startswith("loss")})
