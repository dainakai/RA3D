"""Evaluate event reranking on released scene-wise predictions, without reconstructing images."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from ra3d.config import DEVELOPMENT_SEEDS, TERMINAL_SEED
from ra3d.evaluation import event_curve
from ra3d.io import read_table, write_json, write_table
from ra3d.rerank import (
    development_scene,
    event_features,
    event_targets,
    fit_ranker,
    load_reranker,
    rank_events,
    rerank,
)


def report(before, after, truth, output):
    output = Path(output)
    results = {}
    for name, predictions in (("paper", before), ("motion", after)):
        curve, summary = event_curve(predictions, truth)
        summary["max_f1"] = float(curve.f1.max())
        for r in (0.8, 0.9):
            rows = curve[curve.recall >= r]
            summary[f"first_at_recall_{r:.2f}"] = None if rows.empty else rows.iloc[0].to_dict()
        summary["per_scene_ap"] = {
            seed: event_curve({seed: pred}, {seed: truth[seed]})[1]["event_ap"]
            for seed, pred in predictions.items()
        }
        results[name] = summary
        write_table(curve, output / f"{name}_pr.parquet")
    write_json(results, output / "metrics.json")
    return results


def evaluate(root, output, terminal_model=None):
    before, after, truth = {}, {}, {}
    if terminal_model is None:
        # This cross-validation is conditional on existing OOF proposals. The
        # underlying cascade is not refitted here. Keep a separate final test.
        parts = {}
        for seed in DEVELOPMENT_SEEDS:
            p, t, g, _ = development_scene(root, seed)
            before[seed], truth[seed] = p, g
            parts[seed] = event_features(p, t), event_targets(p, g)
        for seed, (x, _) in parts.items():
            ranker = fit_ranker([part for s, part in parts.items() if s != seed])
            after[seed] = rank_events(before[seed], x, ranker)
    else:
        seed = TERMINAL_SEED
        ranker = load_reranker(terminal_model)
        p = read_table(root / f"predictions/3d/validation/seed{seed}.parquet")
        p["score"] = p.relation_attention_3d
        t = read_table(root / f"tracking/validation/seed{seed}/smoothedtrajs.parquet")
        truth[seed] = read_table(root / f"labels/validation/seed{seed}/collision_events.parquet")
        start = perf_counter()
        before[seed], after[seed] = p, rerank(p, t, ranker)
        print(f"Rerank wall time {perf_counter() - start:.3f} s (in memory)")
    for seed, p in after.items():
        write_table(p, output / f"seed{seed}.parquet")
    return report(before, after, truth, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--terminal-model", type=Path, help="Run only the held-out scene with this frozen model"
    )
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    with threadpool_limits(limits=args.cpu_threads):
        result = evaluate(args.data, args.output, args.terminal_model)
    for name, metrics in result.items():
        print(name, metrics)
