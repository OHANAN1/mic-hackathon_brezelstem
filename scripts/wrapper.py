"""stem_vlm.py - feature-augmented Qwen2-VL wrapper: STEM image -> 2D crystal structure.

  python stem_vlm.py --model /path/to/finetuned --calibrate             # check features on train split
  python stem_vlm.py --model /path/to/finetuned --mode image+features   # predict test split + metrics
Modes for the ablation: image | image+features | features
"""
import argparse, csv, re
from collections import Counter

import numpy as np
import torch
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from scipy.stats import entropy, wasserstein_distance
from skimage.feature import match_template
from pymatgen.core import Composition, Lattice, Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

PX = 0.05         # Angstrom per pixel
PSF_SIGMA = 0.5   # Angstrom; Gaussian PSF width from the paper (verify with --calibrate)
PAPER_C2DB = {"a": (0.02, 0.69), "b": (0.02, 0.72), "gamma": (0.01, 1.94),
              "spacegroup": (0.52, 7.00), "weight": (0.03, 1.69)}   # Table 1: (KLD, EMD)


# ---------------------------------------------------------------- structure text <-> pymatgen
def parse_structure(text):
    """'a b c  alpha beta gamma  El x y z ...' -> Structure, or None if malformed."""
    tok = text.replace(",", " ").split()
    try:
        abc, ang = [float(t) for t in tok[:3]], [float(t) for t in tok[3:6]]
        species, coords, i = [], [], 6
        while i + 3 < len(tok) and re.fullmatch(r"[A-Z][a-z]?", tok[i]):
            species.append(tok[i])
            coords.append([float(t.rstrip(".")) for t in tok[i + 1:i + 4]])
            i += 4
        s = Structure(Lattice.from_parameters(*abc, *ang), species, coords)
        return s if species and np.isfinite(s.lattice.matrix).all() and s.volume > 1 else None
    except Exception:
        return None


def format_structure(s):
    lines = ["%.2f %.2f %.2f" % s.lattice.abc, "%.1f %.1f %.1f" % s.lattice.angles]
    lines += ["%s %.3f %.3f %.3f" % (site.specie.symbol, *site.frac_coords) for site in s]
    return "\n".join(lines)


def get_formula(question):
    m = re.search(r"formula is\s+([A-Za-z0-9]+)", question)
    return m.group(1) if m else ""


# ---------------------------------------------------------------- deterministic image features
def _gray(image):
    return np.asarray(image.convert("L"), dtype=float) / 255.0


def _cross2(u, v):
    return u[0] * v[1] - u[1] * v[0]


def _local_maxima(arr, size, thresh):
    mx = ndi.maximum_filter(arr, size=size, mode="constant", cval=-np.inf)
    return np.nonzero((arr == mx) & (arr > thresh))


def _quad_peak(arr, y, x, r):
    """Least-squares 2D quadratic around (y, x): sub-pixel (y, x), height, curvature eigenvalues."""
    if y - r < 0 or x - r < 0 or y + r + 1 > arr.shape[0] or x + r + 1 > arr.shape[1]:
        return float(y), float(x), float(arr[y, x]), None
    dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
    A = np.stack([np.ones_like(dx), dx, dy, dx**2, dy**2, dx * dy], -1).reshape(-1, 6).astype(float)
    c = np.linalg.lstsq(A, arr[y - r:y + r + 1, x - r:x + r + 1].ravel(), rcond=None)[0]
    H = np.array([[2 * c[3], c[5]], [c[5], 2 * c[4]]])
    ev = np.linalg.eigvalsh(H)
    if ev.max() >= 0:                                   # not a proper maximum
        return float(y), float(x), float(arr[y, x]), None
    off = np.clip(-np.linalg.solve(H, c[1:3]), -r, r)   # (dx, dy) of the vertex
    return y + off[1], x + off[0], float(c[0] + 0.5 * c[1:3] @ off), ev


def _pick_basis(v1, v2):
    """Deterministic convention: a = shortest vector pointing most along +x;
    b = shortest partner at an obtuse (or right) angle to a, pointing towards +y."""
    n = np.linalg.norm
    cand = [s * w for w in (v1, v2, v1 + v2, v1 - v2) for s in (1, -1)]
    lmin = min(n(w) for w in cand)
    a = max((w for w in cand if n(w) <= 1.03 * lmin), key=lambda w: (round(w[0] / n(w), 1), w[1]))
    part = [w for w in cand if abs(_cross2(a, w)) > 0.2 * n(a) * n(w) and a @ w <= 0.05 * n(a) * n(w)]
    lb = min(n(w) for w in part)
    b = max((w for w in part if n(w) <= 1.03 * lb), key=lambda w: w[1])
    return a, b


def _bravais(a, b, gamma):
    eq, cg = abs(a - b) / max(a, b) < 0.03, np.cos(np.radians(gamma))
    if eq and min(abs(gamma - 120), abs(gamma - 60)) < 2: return "hexagonal"
    if eq and abs(gamma - 90) < 2: return "square"
    if abs(gamma - 90) < 2: return "rectangular"
    if eq or abs(a + 2 * b * cg) / a < 0.05 or abs(b + 2 * a * cg) / b < 0.05: return "centered-rectangular"
    return "oblique"


def extract_features(image):
    """Projected lattice (from the autocorrelation), atomic columns per cell, noise level."""
    img = _gray(image)
    sm = ndi.gaussian_filter(img, 2)
    res = img - sm
    noise = 1.4826 * np.median(np.abs(res - np.median(res)))
    bg = np.percentile(sm, 5)
    rng = max(sm.max() - bg, 1e-6)
    feats = {"noise": float(noise / rng), "lattice": None, "columns": []}

    # lattice vectors = strongest non-central peaks of the overlap-normalised autocorrelation
    x = sm - sm.mean()
    ov = fftconvolve(np.ones_like(x), np.ones_like(x), mode="full")
    ac = fftconvolve(x, x[::-1, ::-1], mode="full") / np.maximum(ov, 1)
    ac[ov < 0.15 * x.size] = 0.0
    c = np.array(ac.shape) // 2
    v0 = ac[c[0], c[1]]
    if v0 <= 0:
        return feats
    ys, xs = _local_maxima(ac, 21, 0.2 * v0)
    pk = [_quad_peak(ac, y, x_, 6) for y, x_ in zip(ys, xs) if np.hypot(y - c[0], x_ - c[1]) > 30]
    if len(pk) < 2:
        return feats
    P = np.array([[p[1] - c[1], p[0] - c[0]] for p in pk])      # shift vectors (x, y) in px
    h = np.minimum([p[2] for p in pk], v0)
    P = P[h >= 0.75 * h.max()]                                   # keep true translations only
    P = P[np.argsort(np.linalg.norm(P, axis=1))]
    v1 = P[0]
    v2 = next((p for p in P[1:] if abs(_cross2(v1, p)) > 0.2 * np.linalg.norm(v1) * np.linalg.norm(p)), None)
    if v2 is None:
        return feats
    B = np.array([v1, v2])
    hk = np.round(P @ np.linalg.inv(B))                          # refine with all indexed peaks
    ok = np.abs(P - hk @ B).max(1) < 3
    if np.linalg.matrix_rank(hk[ok]) == 2:
        B = np.linalg.lstsq(hk[ok], P[ok], rcond=None)[0]
    a, b = _pick_basis(B[0], B[1])
    la, lb = np.linalg.norm(a) * PX, np.linalg.norm(b) * PX
    gamma = float(np.degrees(np.arccos(np.clip(a @ b / (la * lb / PX**2), -1, 1))))
    feats["lattice"] = {"a": float(la), "b": float(lb), "gamma": gamma,
                        "type": _bravais(la, lb, gamma), "confidence": float(h.max() / v0)}

    # atomic columns: sub-pixel peaks, folded into one cell (origin = brightest column near centre)
    cols = []
    for y, x_ in zip(*_local_maxima(sm, 15, bg + max(0.05 * rng, noise))):
        py, px_, hgt, ev = _quad_peak(sm, y, x_, 5)
        if ev is None or hgt <= bg:
            continue
        amp = hgt - bg
        cols.append((px_, py, amp, np.sqrt(amp / np.sqrt(ev[0] * ev[1])) * PX, np.sqrt(ev.min() / ev.max())))
    if not cols:
        return feats
    pos, amp = np.array([k[:2] for k in cols]), np.array([k[2] for k in cols])
    bright = np.nonzero(amp >= 0.95 * amp.max())[0]
    origin = pos[bright[np.argmin(np.linalg.norm(pos[bright] - np.array(img.shape[::-1]) / 2, axis=1))]]
    Bm = np.array([a, b])
    inv, groups = np.linalg.inv(Bm), []
    for (cx, cy, am, w, e) in cols:
        f = (np.array([cx, cy]) - origin) @ inv
        for g in groups:
            d = f - g[0][0]
            d -= np.round(d)
            if np.linalg.norm(d @ Bm) * PX < 0.3:                # same column in another cell
                g.append((g[0][0] + d, am, w, e))
                break
        else:
            groups.append([(f, am, w, e)])
    out = []
    for g in groups:
        f = np.round(np.mean([m[0] for m in g], axis=0), 3) % 1.0
        out.append((f[0], f[1], *np.mean([m[1:] for m in g], axis=0)))
    amax = max(k[2] for k in out)
    feats["columns"] = sorted(((fx, fy, i / amax, w, e) for fx, fy, i, w, e in out), key=lambda k: -k[2])
    return feats


def features_to_text(feats, formula):
    lines = [f"Image measurements (pixel {PX} A, noise {feats['noise']:.2f}):"]
    lat = feats["lattice"]
    if lat is None:
        lines.append("lattice not detected")
    else:
        lines.append(f"projected lattice a={lat['a']:.2f} b={lat['b']:.2f} gamma={lat['gamma']:.1f} "
                     f"type={lat['type']} confidence={lat['confidence']:.2f}")
        lines.append(f"{len(feats['columns'])} columns per cell (x y intensity width_A ellipticity):")
        lines += ["%.3f %.3f %.2f %.2f %.2f" % k for k in feats["columns"]]
    try:
        z = {el.symbol: el.Z ** 1.7 for el in Composition(formula).elements}
        lines.append("relative single-atom intensity: " +
                     " ".join(f"{k}={v / max(z.values()):.2f}" for k, v in z.items()))
    except Exception:
        pass
    return "\n".join(lines)


# ---------------------------------------------------------------- retrieval from the train split
def _similarity(c1, c2):
    s = 2.0 * (c1.reduced_composition.anonymized_formula == c2.reduced_composition.anonymized_formula)
    e1, e2 = set(c1.elements), set(c2.elements)
    s += len(e1 & e2) / len(e1 | e2)
    g1, g2 = sorted(e.group for e in e1), sorted(e.group for e in e2)
    if len(g1) == len(g2):
        s += 1.0 - np.mean(np.abs(np.subtract(g1, g2))) / 18
    return s


class Retriever:
    def __init__(self, rows):
        self.items = []
        for r in rows:
            try:
                f = get_formula(r["question"])
                self.items.append((r["id"], Composition(f), f, r["answer"]))
            except Exception:
                pass

    def text(self, formula, k=2, exclude_id=None):
        try:
            c = Composition(formula)
        except Exception:
            return ""
        pool = [it for it in self.items if it[0] != exclude_id]   # leave-one-out for training prompts
        best = sorted(pool, key=lambda it: -_similarity(c, it[1]))[:k]
        return "Similar training structures:\n" + "\n".join(f"{it[2]}:\n{it[3]}" for it in best)


# ---------------------------------------------------------------- forward simulation check
def simulate(s, size=512):
    """Paper's Eq. 1-2: Z^1.7 point atoms projected along c, convolved with a Gaussian PSF."""
    if min(s.lattice.a, s.lattice.b) < 1.0:
        raise ValueError("unphysical lattice")
    M = s.lattice.matrix
    corners = np.array([[0, 0], [1, 0], [0, 1], [1, 1]]) * size * PX @ np.linalg.inv(M[:2, :2])
    lo, hi = np.floor(corners.min(0)).astype(int) - 1, np.ceil(corners.max(0)).astype(int) + 1
    ii, jj = np.mgrid[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1]
    shifts = np.stack([ii.ravel(), jj.ravel()], 1)
    img = np.zeros((size, size))
    for site in s:
        f = site.frac_coords
        xy = ((f[:2] + shifts) @ M[:2, :2] + f[2] * M[2, :2]) / PX
        x, y = np.round(xy[:, 0]).astype(int), np.round(xy[:, 1]).astype(int)
        ok = (x >= 0) & (x < size) & (y >= 0) & (y < size)
        np.add.at(img, (y[ok], x[ok]), site.specie.Z ** 1.7)
    return ndi.gaussian_filter(img, PSF_SIGMA / PX)


def sim_score(image, s, orientations=range(8)):
    """Best normalised cross-correlation of the image with the re-simulated structure,
    over all translations and the given image orientations. Returns (score, orientation)."""
    try:
        sim, obs, best = simulate(s), _gray(image), (0.0, -1)
        for k in orientations:
            v = np.rot90(sim, k % 4)
            v = v.T if k >= 4 else v
            best = max(best, (float(np.nan_to_num(match_template(v, obs)).max()), k))
        return best
    except Exception:
        return 0.0, -1


def snap_lattice(s, lat, tol=0.10):
    """Copy of s with a, b, gamma replaced by the measured values, if they agree within tol."""
    (a, b, c), (al, be, ga) = s.lattice.abc, s.lattice.angles
    for ma, mb in ((lat["a"], lat["b"]), (lat["b"], lat["a"])):
        for mg in (lat["gamma"], 180 - lat["gamma"]):
            if abs(ma - a) / a < tol and abs(mb - b) / b < tol and abs(mg - ga) < 5:
                return Structure(Lattice.from_parameters(ma, mb, c, al, be, mg), s.species, s.frac_coords)
    return None


# ---------------------------------------------------------------- VLM wrapper
class StemVLM:
    def __init__(self, model_path, train_rows=None, mode="image+features", base_model=None,
                 hybrid=True, n_samples=0):
        self.mode, self.hybrid, self.n_samples = mode, hybrid, n_samples
        self.retriever = Retriever(train_rows) if train_rows is not None else None
        self.proc = AutoProcessor.from_pretrained(base_model or model_path)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            base_model or model_path, torch_dtype="auto", device_map="auto")
        if base_model:                                   # model_path is a LoRA adapter
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, model_path)
        self.model.eval()

    def build_messages(self, row, feats=None, with_answer=False):
        """Same prompt for fine-tuning (with_answer=True) and inference."""
        formula, parts = get_formula(row["question"]), [row["question"]]
        if "features" in self.mode:
            parts.append(features_to_text(feats or extract_features(row["image"]), formula))
        if self.retriever:
            parts.append(self.retriever.text(formula, exclude_id=row["id"]))
        content = ([{"type": "image"}] if "image" in self.mode else []) + \
                  [{"type": "text", "text": "\n\n".join(p for p in parts if p)}]
        msgs = [{"role": "user", "content": content}]
        if with_answer:
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": row["answer"]}]})
        return msgs

    @torch.inference_mode()
    def _generate(self, msgs, image, sample=False):
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        images = [image.convert("RGB")] if "image" in self.mode else None
        inputs = self.proc(text=[text], images=images, return_tensors="pt").to(self.model.device)
        kw = dict(do_sample=True, temperature=0.7) if sample else dict(do_sample=False)   # greedy by default
        out = self.model.generate(**inputs, max_new_tokens=512, **kw)
        return self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    def predict(self, row):
        image, formula = row["image"], get_formula(row["question"])
        feats = extract_features(image)
        msgs = self.build_messages(row, feats)
        texts = [self._generate(msgs, image)] + [self._generate(msgs, image, True) for _ in range(self.n_samples)]
        cands = []
        for t in texts:
            s = parse_structure(t)
            if s is None:
                continue
            cands.append(s)
            if self.hybrid and feats["lattice"]:
                snapped = snap_lattice(s, feats["lattice"])
                if snapped is not None:
                    cands.append(snapped)
        if not cands:
            return {"id": row["id"], "prediction": texts[0], "valid": False, "formula_ok": False, "sim_score": 0.0}

        def key(s):                                     # stoichiometry first, then image agreement
            try:
                ok = Composition(formula).reduced_formula == s.composition.reduced_formula
            except Exception:
                ok = False
            return ok, sim_score(image, s)[0]

        (ok, score), best = max(((key(s), s) for s in cands), key=lambda t: t[0])
        return {"id": row["id"], "prediction": format_structure(best), "valid": True,
                "formula_ok": ok, "sim_score": score}


# ---------------------------------------------------------------- evaluation
def _props(s):
    try:
        sg = SpacegroupAnalyzer(s, symprec=0.1).get_space_group_number()
    except Exception:
        sg = np.nan
    return {"a": s.lattice.a, "b": s.lattice.b, "gamma": s.lattice.gamma,
            "spacegroup": sg, "weight": float(s.composition.weight)}


def evaluate(pred, ref):
    """pred, ref: dict id -> structure text. Per-structure metrics plus the paper's KLD/EMD."""
    matcher = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
    P, R, rms, rms_A = [], [], [], []
    for k, rt in ref.items():
        r, p = parse_structure(rt), parse_structure(pred.get(k, ""))
        if r is None or p is None:
            continue
        P.append(_props(p)); R.append(_props(r))
        try:
            d = matcher.get_rms_dist(r, p)
        except Exception:
            d = None
        if d is not None:
            rms.append(d[0]); rms_A.append(d[0] * (r.volume / len(r)) ** (1 / 3))
    n = len(ref)
    out = {"n": n, "valid": len(P) / n, "match_rate": len(rms) / n,
           "rms_normalised": float(np.mean(rms)) if rms else np.nan,
           "rmsd_A": float(np.mean(rms_A)) if rms_A else np.nan}
    for key in ("a", "b", "gamma"):
        out[f"mae_{key}"] = float(np.mean([abs(p[key] - r[key]) for p, r in zip(P, R)])) if P else np.nan
    print(f"valid {out['valid']:.3f} | match rate {out['match_rate']:.3f} | "
          f"RMSD {out['rmsd_A']:.3f} A (normalised {out['rms_normalised']:.4f}, matched only) | "
          f"MAE a {out['mae_a']:.3f} A, b {out['mae_b']:.3f} A, gamma {out['mae_gamma']:.2f} deg")
    print(f"{'property':<12}{'KLD':>8}{'EMD':>8}{'paper KLD':>11}{'paper EMD':>11}")
    for key, (pk, pe) in PAPER_C2DB.items():
        t, q = np.array([r[key] for r in R]), np.array([p[key] for p in P])
        t, q = t[np.isfinite(t)], q[np.isfinite(q)]
        if not len(t) or not len(q):
            continue
        bins = np.histogram_bin_edges(np.concatenate([t, q]), bins=20)
        out[f"kld_{key}"] = float(entropy(np.histogram(t, bins)[0] + 1e-6, np.histogram(q, bins)[0] + 1e-6))
        out[f"emd_{key}"] = float(wasserstein_distance(t, q))
        print(f"{key:<12}{out[f'kld_{key}']:>8.2f}{out[f'emd_{key}']:>8.2f}{pk:>11.2f}{pe:>11.2f}")
    return out


def calibrate(rows, n=200):
    """Run before anything else: are the measured lattices right, and do true structures re-simulate?"""
    da, dg, scores, orient, total = [], [], [], Counter(), 0
    for row in rows.select(range(min(n, len(rows)))):
        ref = parse_structure(row["answer"])
        if ref is None:
            continue
        total += 1
        sc, k = sim_score(row["image"], ref)
        scores.append(sc); orient[k] += 1
        lat = extract_features(row["image"])["lattice"]
        if lat:
            da.append(np.abs(np.subtract(sorted([lat["a"], lat["b"]]), sorted([ref.lattice.a, ref.lattice.b]))).mean())
            dg.append(min(abs(lat["gamma"] - ref.lattice.gamma), abs(180 - lat["gamma"] - ref.lattice.gamma)))
    print(f"lattice detected: {len(da)}/{total}")
    if da:
        print(f"|a,b| error: mean {np.mean(da):.3f} A, median {np.median(da):.3f} A | "
              f"gamma error: mean {np.mean(dg):.2f} deg")
    if scores:
        print(f"sim score of TRUE structures: mean {np.mean(scores):.3f}, 5th pct {np.percentile(scores, 5):.3f}")
    print(f"best orientation counts: {dict(orient)}")


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local path to fine-tuned weights")
    ap.add_argument("--base-model", default=None, help="local base model, if --model is a LoRA adapter")
    ap.add_argument("--dataset", default="knc6/microscopygpt-c2db-stem")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--mode", default="image+features", choices=["image", "image+features", "features"])
    ap.add_argument("--no-retrieval", action="store_true")
    ap.add_argument("--no-hybrid", action="store_true")
    ap.add_argument("--n-samples", type=int, default=0, help="extra sampled candidates (0 = deterministic)")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--out", default="predictions.csv")
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset(args.dataset)
    train, test = ds[args.train_split], ds[args.test_split]
    if args.calibrate:
        calibrate(train)
        raise SystemExit

    torch.manual_seed(0)
    index = None if args.no_retrieval else train.select_columns(["id", "question", "answer"])
    vlm = StemVLM(args.model, index, args.mode, args.base_model, not args.no_hybrid, args.n_samples)
    results = [vlm.predict(row) for row in test]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader(); w.writerows(results)
    evaluate({r["id"]: r["prediction"] for r in results}, {row["id"]: row["answer"] for row in test})