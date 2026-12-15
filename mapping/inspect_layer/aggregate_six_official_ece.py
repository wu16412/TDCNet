#!/usr/bin/env python3
"""Merge vis0..vis4 + texture npz → six-route majority Acc + official ECE.

p_off_six = mean of six route-mean convert_to_prob (equals mean of 120 y0 if mc=20 each).
Acc from concatenating all pred_mc votes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

INSPECT = Path(__file__).resolve().parent
if str(INSPECT) not in sys.path:
    sys.path.insert(0, str(INSPECT))

try:
    from ira_calibration import official_ece
except ImportError:
    import torch

    def official_ece(probs_2class, labels, n_bins=10, eps=1e-4):
        p = torch.as_tensor(np.asarray(probs_2class), dtype=torch.float32).clamp(eps, 1.0 - eps)
        y = torch.as_tensor(np.asarray(labels), dtype=torch.int64)
        from torchmetrics.classification import MulticlassCalibrationError

        return float(
            MulticlassCalibrationError(num_classes=int(p.shape[1]), n_bins=n_bins, norm="l1")(p, y)
        )

DEFAULT_ROUTES = [f"vis{i}" for i in range(5)] + ["texture"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-dir", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--mc-trials", type=int, default=20)
    ap.add_argument("--positive-idx", type=int, default=1)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument(
        "--routes",
        nargs="+",
        default=None,
        help="default vis0..vis4 + texture; ViT+Crop five-route: vis0 vis1 vis2 vis3 vis4",
    )
    args = ap.parse_args()
    routes = list(args.routes) if args.routes else list(DEFAULT_ROUTES)
    packs = {}
    for route in routes:
        path = args.in_dir / f"{args.split}_{route}_mc{args.mc_trials}.npz"
        if not path.is_file():
            raise SystemExit(f"missing {path}")
        packs[route] = np.load(path, allow_pickle=True)

    keys0 = [str(x) for x in packs[routes[0]]["keys"].tolist()]
    y = np.asarray(packs[routes[0]]["y"], dtype=np.int64)
    for route in routes[1:]:
        keys = [str(x) for x in packs[route]["keys"].tolist()]
        if keys != keys0:
            raise SystemExit(f"key order mismatch: {route}")
        if not np.array_equal(packs[route]["y"], y):
            raise SystemExit(f"label mismatch: {route}")

    votes = np.concatenate([packs[r]["pred_mc"] for r in routes], axis=1)
    n_tb = (votes == args.positive_idx).sum(axis=1)
    n_tot = votes.shape[1]
    pred = np.where(n_tb > n_tot - n_tb, args.positive_idx, 0 if args.positive_idx == 1 else 1).astype(np.int64)
    p_off = np.mean(np.stack([packs[r]["p_off"] for r in routes], axis=0), axis=0)
    p_vote = n_tb / float(n_tot)

    tp = int(((y == args.positive_idx) & (pred == args.positive_idx)).sum())
    fn = int(((y == args.positive_idx) & (pred != args.positive_idx)).sum())
    tn = int(((y != args.positive_idx) & (pred != args.positive_idx)).sum())
    fp = int(((y != args.positive_idx) & (pred == args.positive_idx)).sum())
    n = len(y)
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    metrics = {
        "acc": (tp + tn) / max(n, 1),
        "sens": sens,
        "spec": spec,
        "bacc": 0.5 * (sens + spec),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "n": n,
        "votes": int(n_tot),
        "ece": float("nan"),
        "auc": float("nan"),
        "ap": float("nan"),
        "n_nan": 0,
    }
    finite = np.isfinite(p_off).all(axis=1)
    metrics["n_nan"] = int((~finite).sum())
    if metrics["n_nan"]:
        print(
            f"WARNING: {metrics['n_nan']}/{len(y)} rows have non-finite p_off and are dropped "
            "from ECE/AUC/AP. Those are the hardest cases, so the remaining metrics are "
            "biased upward. Repair them with audit_p_off_nan.py instead of reporting this.",
            file=sys.stderr,
        )
    p_ok, y_ok = p_off[finite], y[finite]
    if finite.any():
        metrics["ece"] = official_ece(p_ok, y_ok)
        try:
            from sklearn.metrics import average_precision_score, roc_auc_score

            y_true = (y_ok == args.positive_idx).astype(np.int64)
            metrics["auc"] = float(roc_auc_score(y_true, p_ok[:, args.positive_idx]))
            metrics["ap"] = float(average_precision_score(y_true, p_ok[:, args.positive_idx]))
        except ValueError:
            pass
    tag = "six" if routes == DEFAULT_ROUTES else "ens"
    out = {
        "mode": "parallel_routes",
        "routes": routes,
        "metrics": metrics,
        "note": (
            "Acc=majority of concatenated MC argmax; "
            "ECE/AUC/AP=mean convert_to_prob over route-means (official 10-bin L1). "
            "Per-route seed=3136+route_id."
        ),
        "p_vote_mean": float(p_vote.mean()),
    }
    dest = args.out_json or (args.in_dir / f"{args.split}_{tag}_mc{args.mc_trials}.json")
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    m = metrics
    print(
        f"[{tag}] Acc {m['acc']:.4f} Sens {m['sens']:.4f} Spec {m['spec']:.4f} "
        f"BAcc {m['bacc']:.4f} AUC {m['auc']:.4f} AP {m['ap']:.4f} ECE {m['ece']:.4f} "
        f"TN/FP/FN/TP {m['tn']}/{m['fp']}/{m['fn']}/{m['tp']}"
    )
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
