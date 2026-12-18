"""Build the 7 JARVIS-Leaderboard files for AI/AtomGen/c2db_stem."""
import argparse, json, os, zipfile
from pymatgen.core import Lattice
from jarvis.core.atoms import Atoms
from jarvis.io.vasp.inputs import Poscar
from common import parse_structure

KEYS = ["a", "b", "c", "alpha", "beta", "gamma"]

def load_test(path):
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read(z.namelist()[0]))["test"]

def one_line(s):
    return s.replace("\r", "").replace("\n", "\\n")

def lattice_params(poscar_text):
    lat = Poscar.from_string(poscar_text.replace("\\n", "\n")).atoms.lattice
    return list(lat.abc) + list(lat.angles)

def write(out, name, rows):
    with zipfile.ZipFile(os.path.join(out, name + ".csv.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(name + ".csv", "id,target,prediction\n" + "\n".join(rows) + "\n")

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True)    # e.g. preds/ext_s0.jsonl
ap.add_argument("--bench", required=True)   # .../jarvis_leaderboard/benchmarks/AI/AtomGen
ap.add_argument("--out", required=True)     # .../jarvis_leaderboard/contributions/brezelstem
args = ap.parse_args()

bench = load_test(os.path.join(args.bench, "c2db_stem.json.zip"))

pred, bad = {}, []
for line in open(args.pred):
    r = json.loads(line)
    i = r["id"].removeprefix("test-")
    try:
        d = parse_structure(r["prediction"])
        mat = Lattice.from_parameters(*d["lengths"], *d["angles"]).matrix
        atoms = Atoms(lattice_mat=mat, elements=d["elements"], coords=d["frac"], cartesian=False)
        pred[i] = (one_line(Poscar(atoms).to_string()), list(d["lengths"]) + list(d["angles"]))
    except Exception:
        bad.append(i)

missing = sorted(set(bench) - set(pred) - set(bad))
extra = sorted(set(pred) - set(bench))
print(f"benchmark ids: {len(bench)}  parsed predictions: {len(pred)}")
print(f"unparseable: {len(bad)}  missing: {len(missing)}  not in benchmark: {len(extra)}")
if bad or missing or extra:
    raise SystemExit(f"STOP, nothing written.\nunparseable={bad[:5]}\nmissing={missing[:5]}\nextra={extra[:5]}")

os.makedirs(args.out, exist_ok=True)
ids = list(bench)
write(args.out, "AI-AtomGen-stem-c2db-test-rmse",
      [f"{i},{one_line(bench[i])},{pred[i][0]}" for i in ids])

for k, key in enumerate(KEYS):
    f = os.path.join(args.bench, f"c2db_stem_{key}.json.zip")
    tgt = load_test(f) if os.path.exists(f) else {i: lattice_params(bench[i])[k] for i in ids}
    write(args.out, f"AI-AtomGen-stem_{key}-c2db-test-mae",
          [f"{i},{tgt[i]},{round(pred[i][1][k], 4)}" for i in ids])
print("wrote 7 files to", args.out)
