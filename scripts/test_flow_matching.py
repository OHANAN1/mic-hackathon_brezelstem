"""Smoke test of modules/flow_matching.py on mock data (no downloads).

Run from the repo root:  uv run python -m scripts.test_flow_matching
Part 1 needs only numpy/torch/pandas. Parts 2 and 3 (main.py's data dict with dscribe SOAP,
one model and 12-species subsets, fucrimodo target files) run when fucrimodo (and dscribe)
are installed, and are skipped otherwise.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from modules import flow_matching as fm

rng = np.random.default_rng(0)
tmp = Path(tempfile.mkdtemp())

# --------------------------------------------------------------------------- part 1: synthetic
# hidden "structure" z -> image features (2048-d) and atomic features (3000-d, nonlinear in z)
def mock(n, A, B):
    z = rng.normal(size=(n, 6)).astype(np.float32)
    X = z @ A + 0.1 * rng.normal(size=(n, 2048))
    Y = np.tanh(z @ B) ** 2 + 0.01 * rng.normal(size=(n, B.shape[1]))
    return X.astype(np.float32), Y.astype(np.float32)

A, B = rng.normal(size=(6, 2048)), rng.normal(size=(6, 3000)) * 0.7
Xtr, Ytr = mock(400, A, B)
Xte, Yte = mock(60, A, B)
ids_tr = [f"MoS2-{i:04d}_1x1x1_001" for i in range(400)]
ids_te = [f"MoS2-t{i:03d}_1x1x1_001" for i in range(60)]

# target transform: centre + PCA(k = n-1) + scale is lossless on the training rows
tt = fm.TargetTransform.fit(Ytr)
assert tt.dim == 399, tt.dim
assert np.allclose(tt.inverse(tt.forward(Ytr)), Ytr, atol=1e-3), np.abs(tt.inverse(tt.forward(Ytr)) - Ytr).max()
assert abs(float((tt.forward(Ytr) ** 2).mean()) - 1) < 1e-3
tt_none = fm.TargetTransform.fit(Ytr, None)
assert tt_none.dim == 3000 and np.allclose(tt_none.inverse(tt_none.forward(Ytr)), Ytr, atol=1e-4)

# join on id regardless of row order, dropping ids without atomic features
perm = rng.permutation(400)[:350]
ia, ib = fm.align(ids_tr, [ids_tr[i] for i in perm])
assert len(ia) == 350 and all(ids_tr[i] == ids_tr[perm[j]] for i, j in zip(ia, ib))

cfg = fm.FlowMatchingConfig(epochs=150, hidden=256, n_blocks=3, batch_size=64, lr=1e-3, n_steps=20,
                            n_samples=8, log_every=50, device="cpu")
model, rep = fm.train(ids_tr, Xtr, Ytr, ids_te, Xte, Yte, cfg)
h = rep["history"]
assert h[-1]["train_loss"] < 0.6 * h[0]["train_loss"], (h[0], h[-1])
assert rep["flow"]["mse"] < 0.7 * rep["baseline_train_mean"]["mse"], rep["flow"]
Yp, Ys = rep["_pred"]
assert Yp.shape == Yte.shape and Ys.shape == Yte.shape and np.isfinite(Yp).all()
S = model.sample(Xte[:5], n_samples=3)
assert S.shape == (3, 5, 3000)
# guidance path runs
assert np.isfinite(model.sample(Xte[:2], n_samples=2, guidance=2.0)).all()

# save / load gives identical samples
model.save(tmp / "m.pt")
m2 = fm.FlowMatchingModel.load(tmp / "m.pt")
assert np.allclose(m2.sample(Xte[:4], n_samples=2, seed=7), model.sample(Xte[:4], n_samples=2, seed=7), atol=1e-5)
assert m2.meta["train_ids"] == ids_tr
print("part 1 (synthetic) OK:", {k: round(v["mse"], 5) for k, v in rep.items()
                                  if isinstance(v, dict) and "mse" in v})

# --------------------------------------------------------------------------- part 2: SOAP + CLI
try:
    import fucrimodo  # noqa: F401
    import dscribe  # noqa: F401
except ImportError:
    print("part 2 skipped: fucrimodo / dscribe not installed")
    print("ALL OK")
    sys.exit(0)

def answer(m, x, a):  # 1H-MX2 monolayer label in the HF `answer` format
    return (f"{a:.3f} {a:.3f} 18.0 90 90 120 {m} 0.000 0.000 0.500 {x} 0.333 0.667 0.414 "
            f"{x} 0.333 0.667 0.586 The miller index is (0 0 1).")

def table(n, prefix, pairs):
    rows = []
    for i in range(n):
        m, x = pairs[i % len(pairs)]
        a = 3.1 + 0.3 * rng.random()
        z = np.array([a, {"Mo": 0, "W": 1}[m], {"S": 0, "Se": 1, "Te": 2}[x]])
        feat = (np.tile(z, 683)[:2048] + 0.05 * rng.normal(size=2048)).astype(np.float32)
        rows.append({"id": f"{m}{x}2-{prefix}{i:03d}_1x1x1_001", "answer": answer(m, x, a), "image_features": feat})
    return pd.DataFrame(rows)

pairs = [("Mo", "S"), ("Mo", "Se"), ("W", "S"), ("W", "Se")]
tr = table(24, "a", pairs)
te = table(6, "b", pairs + [("Mo", "Te")])          # MoTe2 has Te, outside the train species -> skipped

from dscribe.descriptors import SOAP
from modules.export_ase import extract_ase_atoms

soap_params = dict(r_cut=10.0, n_max=4, l_max=4, sigma=0.5, periodic=True, average="outer")


def data_dict(df):
    """Exactly what main.py builds: species = the set's own elements."""
    atoms_list = extract_ase_atoms(df)
    sp = list({s for a in atoms_list for s in a.get_chemical_symbols()})
    soap_obj = SOAP(**soap_params, species=sp)
    return {"id": [a.info["sample_id"] for a in atoms_list], "atoms": atoms_list,
            "soap_descriptor": soap_obj.create(atoms_list), "image_features": df["image_features"].tolist()}


species = fm.sort_species({"S", "Se", "Mo", "W"})
assert species == ["S", "Se", "Mo", "W"], species
data, test_data = data_dict(tr), data_dict(te)        # test_data has Te -> other descriptor length
D = data["soap_descriptor"].shape[1]
# our SOAP == main.py's SOAP (same settings and species, any species order)
assert np.allclose(fm.soap_features(data["atoms"][:3], species, soap_params, verbose=False),
                   data["soap_descriptor"][:3], atol=1e-5)
assert test_data["soap_descriptor"].shape[1] != D

small = dict(epochs=30, hidden=128, n_blocks=2, n_steps=10, n_samples=4, log_every=10, device="cpu")

# main.py's dict -> one model; MoTe2 test row is uncovered, the others get comparable descriptors
out = tmp / "flow"
res = fm.main(data, test_data, soap_params=soap_params, out_dir=out, write_targets=True, **small)
assert list(res["models"]) == ["model"] and res["models"]["model"].meta["species"] == species
assert res["models"]["model"].meta["soap_dim"] == D
assert len(res["test_uncovered"]) == 1 and res["test_uncovered"][0].startswith("MoTe2"), res["test_uncovered"]
pred = res["predictions"]
assert len(pred) == 5 and len(pred.soap_descriptor[0]) == D
assert pd.read_parquet(out / "test_predictions.parquet").id.tolist() == pred.id.tolist()
tfiles = sorted((out / "targets").glob("*.json"))
assert len(tfiles) == 5
from fucrimodo.utils.target_file_parser import load_target_file
soap, feats, notes = load_target_file(str(tfiles[0]))
assert len(feats) == D and soap.species == species and soap.get_number_of_features() == D
print("estimated species of", tfiles[0].stem, notes["estimated_species"] if isinstance(notes, dict) else notes)

# the same as a DataFrame, and a DataFrame with only `answer` (SOAP computed, then cached)
assert fm.main(pd.DataFrame({k: list(v) for k, v in data.items()}), None, verbose=False,
               **{**small, "epochs": 2})["models"]["model"].meta["soap_dim"] == D
import contextlib, io as _io
for _ in range(2):
    buf = _io.StringIO()
    with contextlib.redirect_stdout(buf):
        r2 = fm.main(tr, te, soap_params=soap_params, out_dir=tmp / "flow_answer", **{**small, "epochs": 2})
assert "SOAP from cache" in buf.getvalue() and r2["models"]["model"].meta["soap_dim"] == D
models = fm.load_models(out)
assert list(models) == ["model"] and len(fm.predict(models, test_data)) == 5
print("part 2 (main.py data dict + target files) OK")

# --------------------------------------------------------------------------- part 3: subsets (<= 12 species)
# like split_train_by_elements -n 12: subset_00 = Mo W S Se, subset_01 = Mo S Te
s0 = table(16, "c", [("Mo", "S"), ("W", "S"), ("W", "Se")])
s1 = table(12, "d", [("Mo", "S"), ("Mo", "Te")])
summary = pd.DataFrame({"subset": [0, 1], "n_rows": [16, 12], "share": [.57, .43], "n_elements": [4, 3],
                        "elements": ["Mo S Se W", "Mo S Te"]})
te3 = table(8, "e", [("W", "Se"), ("Mo", "Te"), ("Mo", "S"), ("W", "Te")])   # WTe2: no subset covers it

out3 = tmp / "flow_subsets"
res = fm.main([data_dict(s0), data_dict(s1)], data_dict(te3), summary=summary, soap_params=soap_params,
              out_dir=out3, write_targets=True,
              **{**small, "epochs": 20, "hidden": 64, "n_blocks": 1})
assert list(res["models"]) == ["subset_00", "subset_01"]
assert res["models"]["subset_00"].meta["species"] == ["S", "Se", "Mo", "W"]
assert res["models"]["subset_01"].meta["species"] == ["S", "Mo", "Te"]
# MoS2 is in both subsets with 6 rows each -> the larger subset wins
assert fm.route(te3.answer, res["models"]) == ["subset_00", "subset_01", "subset_00", None] * 2
m3 = json.loads((out3 / "metrics.json").read_text())
assert m3["n_test"] == 6 and len(m3["test_uncovered"]) == 2 and all(i.startswith("WTe2") for i in m3["test_uncovered"])
assert sorted(res["predictions"].model.value_counts().items()) == [("subset_00", 4), ("subset_01", 2)]
for name, n in (("subset_00", 4), ("subset_01", 2)):
    assert len(list((out3 / name / "targets").glob("*.json"))) == n
assert list(fm.load_models(out3)) == ["subset_00", "subset_01"]
assert sorted(fm.predict(fm.load_models(out3), te3).model) == sorted(res["predictions"].model)

# more than 12 species in one model is refused before any SOAP work
big = "1 1 1 90 90 90 " + " ".join(f"{e} 0 0 0" for e in "H Li Be B C N O F Na Mg Al Si P".split())
try:
    fm.main(pd.DataFrame({"id": ["big"], "answer": [big], "image_features": [np.zeros(2048, np.float32)]}), verbose=False)
    raise AssertionError("13 species accepted")
except ValueError as e:
    assert "max_species" in str(e), e
print("part 3 (12-species subsets, test routing) OK")
print("ALL OK")
