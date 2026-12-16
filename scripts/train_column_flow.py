"""Flow matching over (z, element) per column, conditioned on the column graph.

    python -m scripts.train_column_flow --graphs out/graphs/graphs.pt --out out/flow
"""

import argparse
import json
from pathlib import Path

import torch

from modules.column_gnn import (ColumnFlow, batches, decode_flow, dims_of, flow_loss, fmt,
                                load_graphs, sample_flow, save_checkpoint, score_graphs,
                                summarise)


@torch.no_grad()
def val_loss(model, samples, bs, dev):
    model.eval()
    torch.manual_seed(1234)  # fixed noise: comparable across epochs
    ls = [float(flow_loss(model, b)) for b in batches(samples, bs, dev)]
    return sum(ls) / max(len(ls), 1)


@torch.no_grad()
def evaluate(model, samples, bs, dev, steps, draws, restrict):
    model.eval()
    parts = []
    for d in range(draws):
        for i, b in enumerate(batches(samples, bs, dev)):
            x = sample_flow(model, b, steps, seed=1000 * d + i)
            parts.append(score_graphs(*decode_flow(model, x, b, restrict), b))
    return summarise(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graphs", default="out/graphs/graphs.pt")
    p.add_argument("--out", default="out/flow")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--hidden", type=int, default=192)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--zscale", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--patience", type=int, default=60)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--no-formula", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(0)
    data, split = load_graphs(args.graphs, args.no_formula)
    cfg = dict(**dims_of(data), hidden=args.hidden, layers=args.layers, zscale=args.zscale)
    model = ColumnFlow(**cfg).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    restrict = not args.no_formula
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best, bad = float("inf"), 0

    for ep in range(args.epochs):
        model.train()
        for b in batches(split["train"], args.batch, args.device, True, ep):
            loss = flow_loss(model, b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        vl = val_loss(model, split["val"], args.batch, args.device)
        if vl < best - 1e-4:
            best, bad = vl, 0
            save_checkpoint(out / "best.pt", "flow", model, cfg, data["vocab"])
        else:
            bad += 1
        msg = f"epoch {ep:4d}  val loss {vl:.4f} (best {best:.4f})"
        if ep % args.eval_every == 0:
            m = evaluate(model, split["val"][:300], args.batch, args.device, args.steps, 1, restrict)
            msg += "  " + fmt(m)
        print(msg)
        if bad >= args.patience:
            break

    ck = torch.load(out / "best.pt", map_location=args.device, weights_only=False)
    model.load_state_dict(ck["state"])
    res = {n: evaluate(model, split[n], args.batch, args.device, args.steps, args.draws, restrict)
           for n in ("val", "test")}
    for n, m in res.items():
        print(f"[{n}] {fmt(m)}")
    (out / "metrics.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()