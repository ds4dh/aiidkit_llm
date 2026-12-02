#!/usr/bin/env python3
"""Select the best validation-set model across repeated training runs and link it as canonical `finetuning/`.

Inspects `validation_results.json` (or `test_results.json` fallback) across
`results/transformer/<split>/<run_id>/finetuning_seeds/seed_<seed>/<task>/hrz(...)`,
selects the model maximizing `validation_all_early_stopping_metric`, writes
`finetuning_seeds/best_model_<task>.json`, and links that checkpoint into
`results/transformer/<split>/<run_id>/finetuning/<task>` so downstream
interpretability, stratification, and web-tool deployment use the selected model.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


def _read_val_score(run_dir: Path) -> float:
    for fname, keys in [
        ("validation_results.json", ("validation_all_early_stopping_metric", "eval_all_early_stopping_metric")),
        ("test_results.json", ("test_all_early_stopping_metric",)),
    ]:
        p = run_dir / fname
        if p.exists():
            try:
                data = json.loads(p.read_text())
                for k in keys:
                    if k in data and data[k] is not None:
                        return float(data[k])
                # Fallback: macro ROC-AUC over 30/60/90d heads
                prefix = "validation_all_roc_auc_label_" if "validation" in fname else "test_all_roc_auc_label_"
                vals = [
                    float(v)
                    for k, v in data.items()
                    if k.startswith(prefix) and any(k.endswith(h) for h in ("_0030d", "_0060d", "_0090d"))
                ]
                if vals:
                    return sum(vals) / len(vals)
            except Exception:
                continue
    return float("-inf")


def main() -> None:
    parser = argparse.ArgumentParser(description="Select best validation seed and link as canonical finetuning/.")
    parser.add_argument("--run-root", type=Path, required=True, help="e.g. results/transformer/random_split/optuna_pt_ft_c8x384_raw_stcond")
    parser.add_argument("--task", type=str, default="multitask_infections")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1234, 1235, 1236, 1237, 1238])
    args = parser.parse_args()

    seeds_root = args.run_root / "finetuning_seeds"
    scores: dict[int, dict] = {}
    best_seed = None
    best_score = float("-inf")
    best_task_dir = None

    for seed in args.seeds:
        task_dir = seeds_root / f"seed_{seed}" / args.task
        if not task_dir.is_dir():
            print(f"[WARN] Missing seed dir: {task_dir}")
            continue
        hrz_dirs = sorted(p for p in task_dir.glob("hrz(*)") if p.is_dir())
        if not hrz_dirs:
            print(f"[WARN] No hrz(*) run inside: {task_dir}")
            continue
        run_dir = hrz_dirs[-1]
        score = _read_val_score(run_dir)
        scores[seed] = {"val_score": score, "run_dir": str(run_dir)}
        print(f"  seed_{seed}: val_score={score:.5f} ({run_dir.name})")
        if score > best_score:
            best_score = score
            best_seed = seed
            best_task_dir = task_dir

    if best_seed is None or best_task_dir is None:
        raise RuntimeError(f"No valid completed seed runs found under {seeds_root} for task={args.task}")

    summary = {
        "task": args.task,
        "best_seed": best_seed,
        "best_val_score": best_score,
        "seeds": scores,
    }
    (seeds_root / f"best_seed_{args.task}.json").write_text(json.dumps(summary, indent=2))
    if args.task == "multitask_infections":
        (seeds_root / "best_seed.json").write_text(json.dumps(summary, indent=2))

    # Link best seed into canonical finetuning/<task>
    canon_ft_dir = args.run_root / "finetuning"
    canon_ft_dir.mkdir(parents=True, exist_ok=True)
    canon_task = canon_ft_dir / args.task
    if canon_task.is_symlink() or canon_task.is_file():
        canon_task.unlink()
    elif canon_task.is_dir():
        shutil.rmtree(canon_task)
    os.symlink(best_task_dir.resolve(), canon_task, target_is_directory=True)
    print(f"Linked best seed (seed_{best_seed}, val={best_score:.5f}) -> {canon_task}")


if __name__ == "__main__":
    main()
