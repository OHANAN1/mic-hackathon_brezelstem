import argparse, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest
from pymatgen.core import Structure, Lattice
from pymatgen.analysis.structure_matcher import StructureMatcher
from common import parse_structure, parse_miller

ERR = ["a", "b", "c", "alpha", "beta", "gamma"]
COLS = (["id", "valid", "match", "rmsd", "formula_ok", "natoms_ok", "miller_ok"]
        + [f"err_{k}" for k in ERR])


def to_struct(d):
    if d is None:
        return None
    try:
        return Structure(Lattice.from_parameters(*d["lengths"], *d["angles"]),
                         d["elements"], d["frac"])
    except Exception:
        return None


def score_file(path, sm):
    rows = []
    for line in open(path):
        r = json.loads(line)
        t = to_struct(parse_structure(r["target"]))
        if t is None:
            continue
        p = to_struct(parse_structure(r["prediction"]))
        o = {"id": r["id"], "valid": p is not None, "match": False}
        tm = parse_miller(r["target"])
        if tm is not None:
            o["miller_ok"] = parse_miller(r["prediction"]) == tm
        if p is not None:
            tp, pp = t.lattice.parameters, p.lattice.parameters
            for k, name in enumerate(ERR):
                o[f"err_{name}"] = abs(pp[k] - tp[k])
            o["formula_ok"] = p.composition.reduced_formula == t.composition.reduced_formula
            o["natoms_ok"] = len(p) == len(t)
            try:
                rms = sm.get_rms_dist(p, t)
            except Exception:
                rms = None
            if rms is not None:
                o["match"], o["rmsd"] = True, float(rms[0])
        rows.append(o)
    return pd.DataFrame(rows).reindex(columns=COLS)


def summarize(df):
    v = df[df.valid]
    s = {"n": len(df), "valid_%": 100 * df.valid.mean(),
         "match_%": 100 * df.match.mean(), "rmsd_matched": df.rmsd.mean(),
         "formula_%": 100 * v.formula_ok.astype(float).mean(),
         "natoms_%": 100 * v.natoms_ok.astype(float).mean(),
         "miller_%": 100 * df.miller_ok.astype(float).mean()}
    for k in ERR:
        s[f"MAE_{k}"] = v[f"err_{k}"].mean()
    return s


def paired(b, e, rng):
    m = b.merge(e, on="id", suffixes=("_b", "_e"))
    out = []
    for col in [f"err_{k}" for k in ERR] + ["rmsd"]:
        mm = m.dropna(subset=[col + "_b", col + "_e"])
        d = (mm[col + "_e"] - mm[col + "_b"]).to_numpy(float)
        if len(d) < 5:
            continue
        boot = rng.choice(d, (5000, len(d))).mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        out.append({"metric": col, "n_paired": len(d), "ext_minus_base": d.mean(),
                    "ci_lo": lo, "ci_hi": hi, "wilcoxon_p": p})
    mb, me = m.match_b.astype(bool), m.match_e.astype(bool)
    only_e, only_b = int((me & ~mb).sum()), int((mb & ~me).sum())
    p = binomtest(only_e, only_e + only_b, 0.5).pvalue if only_e + only_b else 1.0
    print(f"match: ext-only={only_e} base-only={only_b}  McNemar exact p={p:.4g}")
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--ext", nargs="+", required=True, help="same order/seeds as --base")
    args = ap.parse_args()
    sm = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 200, "display.float_format", "{:.4f}".format)

    summ = {}
    for bf, ef in zip(args.base, args.ext):
        b, e = score_file(bf, sm), score_file(ef, sm)
        summ[bf], summ[ef] = summarize(b), summarize(e)
        print(f"\n=== paired: {ef} vs {bf} (negative error diff = ext better) ===")
        print(paired(b, e, rng).to_string(index=False))
    print("\n=== summary ===")
    print(pd.DataFrame(summ).T.to_string())
