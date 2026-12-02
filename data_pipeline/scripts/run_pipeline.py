#!/usr/bin/env python3
"""
Unified CLI runner for the STCS v4.0 preprocessing pipeline.

Produces compact, single-copy artifacts (zero duplicated per-FUP folders):
  1. ``teav/``         — portable pre-tokenized t-EAV stores (~17 MB total)
  2. ``classic_ml/``   — portable vectorized Classic ML stores (~20 MB total)
  3. ``longitudinal/`` — 30-day rolling longitudinal Parquet panels (~86 MB total)
  4. ``fastehr/``      — optional native FastEHR SQLite DB + PolarsDataset (+ BEHRT Parquet)

Example
-------
    .venv/bin/python scripts/run_pipeline.py --output-dir data/processed/v4.0
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

os.umask(0o002)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.constants import (
    DEFAULT_OUTPUT_DIR,
    FOLLOW_UP_LIST,
    HORIZON_LIST,
    INPUT_DIR,
    MAX_FOLLOW_UP_YEARS,
    MIN_TEST_SAMPLES,
    SPLIT_STRATEGIES,
    TIME_STEP_DAYS_LIST,
)
from src.core.labels import LabelEngine
from src.core.store import STCSStore
from src.core.tabular_engine import TabularFeatureEngine
from src.datasets.classic_ml import ClassicMLStore
from src.datasets.fastehr import build_fastehr_polars_dataset
from src.datasets.longitudinal import LongitudinalBuilder
from src.datasets.teav import TEAVStore

ALL_TARGETS = ["teav", "classic_ml", "longitudinal", "fastehr", "behrt"]


def main() -> None:
    parser = argparse.ArgumentParser(description="STCS v4.0 preprocessing pipeline")
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--targets", nargs="+", default=ALL_TARGETS, choices=ALL_TARGETS)
    parser.add_argument("--strategies", nargs="+", default=SPLIT_STRATEGIES)
    parser.add_argument("--load-splits-dir", type=Path, default=None)
    parser.add_argument("--min-test-samples", type=int, default=MIN_TEST_SAMPLES)
    args = parser.parse_args()

    output_splits_dir = args.output_dir / "splits"
    output_splits_dir.mkdir(parents=True, exist_ok=True)
    if args.load_splits_dir is not None:
        if args.load_splits_dir.resolve() != output_splits_dir.resolve():
            for csv_path in Path(args.load_splits_dir).glob("splits_*.csv"):
                shutil.copy2(csv_path, output_splits_dir / csv_path.name)
        load_splits = True
    else:
        load_splits = False

    pipeline_start = time.perf_counter()
    print(f"[1] Loading STCSStore from {args.input_dir}...")
    store = STCSStore(input_dir=args.input_dir)
    label_engine = LabelEngine(store)
    print(
        f"    Loaded {store.patient_count:,} patients in {time.perf_counter() - pipeline_start:.2f}s | "
        f"rejection_treatments={len(store.tables['rejection_treatments']):,}, "
        f"substance_use={len(store.tables['substance_use']):,}"
    )

    if not load_splits:
        for strategy in args.strategies:
            store.assign_splits(strategy=strategy, save_dir=output_splits_dir)

    if "fastehr" in args.targets or "behrt" in args.targets:
        stage_start = time.perf_counter()
        export_behrt = "behrt" in args.targets
        print(f"\n[2] Building native FastEHR PolarsDataset (train-only meta, behrt={export_behrt})...")
        data_module = build_fastehr_polars_dataset(
            store, output_dir=args.output_dir / "fastehr", num_threads=4,
            global_diagnoses=True, train_only_meta=True, export_behrt=export_behrt,
        )
        print(f"    FastEHR ready in {time.perf_counter() - stage_start:.2f}s | train={len(data_module.train_set)}, val={len(data_module.val_set)}, test={len(data_module.test_set)}, vocab={data_module.train_set.tokenizer.vocab_size}")

    if "teav" in args.targets:
        stage_start = time.perf_counter()
        print(f"\n[3] Building portable teav stores ({len(args.strategies)} strategies)...")
        for strategy in args.strategies:
            split_map, limit_date = store.assign_splits(strategy=strategy, load_dir=output_splits_dir)
            teav_store = TEAVStore.from_store(
                store=store, label_engine=label_engine, split_map=split_map, strategy=strategy,
                limit_date=limit_date, follow_up_list=FOLLOW_UP_LIST, horizons=HORIZON_LIST, min_test_samples=args.min_test_samples,
            )
            saved_dir = teav_store.save(args.output_dir / "teav" / f"{strategy}_split")
            size_mb = sum(path.stat().st_size for path in saved_dir.glob("*") if path.is_file()) / (1024 * 1024)
            print(f"    {strategy:8s} -> {size_mb:.1f} MB (vocab={len(teav_store.vocab)}, eval_fups={len(teav_store.default_eval_follow_ups)})")
        print(f"    teav done in {time.perf_counter() - stage_start:.2f}s")

    tabular_engine = None
    if "classic_ml" in args.targets or "longitudinal" in args.targets:
        engine_start = time.perf_counter()
        tabular_engine = TabularFeatureEngine(store)
        print(f"\n    Indexed TabularFeatureEngine in {time.perf_counter() - engine_start:.2f}s")

    if "classic_ml" in args.targets:
        stage_start = time.perf_counter()
        print(f"\n[4] Building portable classic_ml stores ({len(args.strategies)} strategies)...")
        shared_schema = None
        for strategy in args.strategies:
            split_map, limit_date = store.assign_splits(strategy=strategy, load_dir=output_splits_dir)
            classic_store = ClassicMLStore.from_store(
                store=store, tabular_engine=tabular_engine, label_engine=label_engine, split_map=split_map,
                strategy=strategy, limit_date=limit_date, follow_up_list=FOLLOW_UP_LIST, horizons=HORIZON_LIST,
                min_test_samples=args.min_test_samples, master_schema=shared_schema,
            )
            if shared_schema is None:
                shared_schema = {
                    "columns": classic_store.manifest["master_columns"],
                    "mappings": {col: {int(code): label for code, label in mapping.items()} for col, mapping in classic_store.manifest["categorical_mappings"].items()},
                }
            saved_dir = classic_store.save(args.output_dir / "classic_ml" / f"{strategy}_split")
            size_mb = sum(path.stat().st_size for path in saved_dir.glob("*") if path.is_file()) / (1024 * 1024)
            print(f"    {strategy:8s} -> {size_mb:.1f} MB (cols={len(classic_store.output_columns)}, eval_fups={len(classic_store.default_eval_follow_ups)})")
        print(f"    classic_ml done in {time.perf_counter() - stage_start:.2f}s")

    if "longitudinal" in args.targets:
        stage_start = time.perf_counter()
        print(f"\n[5] Building longitudinal datasets (steps={TIME_STEP_DAYS_LIST})...")
        for step_days in TIME_STEP_DAYS_LIST:
            builder = LongitudinalBuilder(
                store=store, tabular_engine=tabular_engine, label_engine=label_engine,
                step_size_days=step_days, max_follow_up_days=MAX_FOLLOW_UP_YEARS * 365,
            )
            stats = builder.build_and_save_all(
                output_dir=args.output_dir / "longitudinal", split_strategies=args.strategies,
                horizons=HORIZON_LIST, splits_dir=output_splits_dir, load_splits=True,
            )
            print(f"    step={step_days}d -> rows={stats['rows']:,}, splits={stats['saved']} in {time.perf_counter() - stage_start:.2f}s")

    print(f"\nAll requested v4.0 pipeline targets finished in {time.perf_counter() - pipeline_start:.2f}s.")


if __name__ == "__main__":
    main()
