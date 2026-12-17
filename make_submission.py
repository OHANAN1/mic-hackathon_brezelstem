import argparse, json, zipfile
from pymatgen.core import Lattice
from jarvis.core.atoms import Atoms
from jarvis.io.vasp.inputs import Poscar
from common import parse_structure

def poscar_str(text):
    d = parse_structure(text)
    if d is None:
        return None
    try:
        lat = Lattice.from_parameters(*d["lengths"], *d["angles"]).matrix
        atoms = Atoms(lattice_mat=lat, elements=d["elements"],
                      coords=d["frac"], cartesian=False)
        return Poscar(atoms).to_string().replace("\n", "\\n")
    except Exception:
        return None

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True)   # your JSONL from the overnight run
ap.add_argument("--name", required=True)   # benchmark name without .csv.zip
args = ap.parse_args()

rows, bad = ["id,target,prediction"], []
for line in open(args.pred):
    r = json.loads(line)
    t, p = poscar_str(r["target"]), poscar_str(r["prediction"])
    if t is None or p is None:
        bad.append(r["id"])
        continue
    rows.append(f'{r["id"]},{t},{p}')

csv_name = args.name + ".csv"
with zipfile.ZipFile(csv_name + ".zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr(csv_name, "\n".join(rows) + "\n")
print(f"wrote {len(rows) - 1} rows to {csv_name}.zip; unparseable ids: {bad}")
