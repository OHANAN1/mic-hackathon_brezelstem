"""Regression GNN with the flip-invariant loss.

    python -m scripts.train_column_gnn --graphs out/graphs/graphs.pt --out out/gnn
"""

import argparse
import json
from pathlib import Path

import torch

from modules.column_gnn import (ColumnGNN, batches, dims_of, flip_invariant_loss, fmt,
                                load_graphs, predict_gnn, report_splits, save_checkpoint,
                                score_graphs, summarise)
from modules.progress import bar, interactive, say, stage


@torch.no_grad()
def evaluate(model, samples, bs, dev):
    model.eval()
    return summarise([score_graphs(*predict_gnn(model, b), b)
                      for b in batches(samples, bs, dev)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graphs", default="out/graphs/graphs.pt")
    p.add_argument("--out", default="out/gnn")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(0)
    stage(1, 4, "loading graphs")
    data, split = load_graphs(args.graphs)
    say({k: len(v) for k, v in split.items()})

    stage(2, 4, f"building model on {args.device}")
    cfg = dict(**dims_of(data), hidden=args.hidden, layers=args.layers)
    model = ColumnGNN(**cfg).to(args.device)
    say(f"{sum(p.numel() for p in model.parameters()):,} parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best, bad = float("inf"), 0
    n_train = -(-len(split["train"]) // args.batch)
    n_val = max(1, -(-len(split["val"]) // args.batch))

    stage(3, 4, f"training (up to {args.epochs} epochs, early stopping after "
                f"{args.patience} without improvement)")
    ep_bar = bar(range(args.epochs), "epochs")
    for ep in ep_bar:
        model.train()
        tl = 0.0
        for b in bar(batches(split["train"], args.batch, args.device, True, ep),
                     f"epoch {ep + 1}", total=n_train, tty_only=True, leave=False):
            loss = flip_invariant_loss(model(b), b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += float(loss)
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = sum(float(flip_invariant_loss(model(b), b)) for b in
                     batches(split["val"], args.batch, args.device)) / n_val
        if vl < best - 1e-4:
            best, bad = vl, 0
            save_checkpoint(out / "best.pt", "gnn", model, cfg)
        else:
            bad += 1
        ep_bar.set_postfix(train=f"{tl / n_train:.3f}", val=f"{vl:.3f}",
                           best=f"{best:.3f}", stall=f"{bad}/{args.patience}")
        if not interactive():
            say(f"epoch {ep + 1}/{args.epochs}  train {tl / n_train:.4f}  val {vl:.4f}  "
                f"best {best:.4f}  stall {bad}/{args.patience}")
        if ep % 5 == 0 or bad == 0:
            say(f"  val metrics @ epoch {ep + 1}: "
                f"{fmt(evaluate(model, split['val'], args.batch, args.device))}")
        if bad >= args.patience:
            say(f"early stop at epoch {ep + 1}")
            break

    stage(4, 4, "final evaluation (best checkpoint)")
    ck = torch.load(out / "best.pt", map_location=args.device, weights_only=False)
    model.load_state_dict(ck["state"])
    res = report_splits(lambda sub: evaluate(model, sub, args.batch, args.device), split)
    for n, m in res.items():
        say(f"[{n}] {fmt(m)}")
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    say(f"saved {out / 'best.pt'} and {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
