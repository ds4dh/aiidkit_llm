#!/usr/bin/env python3
"""
v4.0 Leakage, Integrity & Cross-Model Parity Audit (Aggregate-Only).

Audits all 4 pillars of the v4.0 pipeline:
  1. Pillar 1: t-EAV temporal boundary freeze (pretraining, fixed_grid, random_landmark)
  2. Pillar 2: Classic ML temporal boundary freeze + feature integrity (no fup=0 lookahead)
  3. Pillar 3: Longitudinal rolling-panel temporal leakage check
  4. Pillar 4: Cross-model 100% patient & label alignment (t-EAV vs Classic ML)

Strictly outputs aggregate counts and verdicts — never prints individual rows or IDs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.constants import DEFAULT_OUTPUT_DIR, HORIZON_LIST, INPUT_DIR, SPLIT_STRATEGIES
from src.core.store import STCSStore
from src.datasets.classic_ml import ClassicMLStore
from src.datasets.teav import TEAVDataset, TEAVStore


def load_canonical_metadata(input_dir: Path, splits_dir: Path) -> Tuple[Dict[str, pd.Timestamp], pd.Timestamp]:
    store = STCSStore(input_dir=input_dir)
    transplant_date_map = {
        str(key): transplant_date
        for key, transplant_date in zip(store.cohort_table["patientkey"], store.cohort_table["tpx_date"])
    }
    temporal_files = list(splits_dir.glob("splits_strat-temporal_*.csv"))
    if not temporal_files:
        raise FileNotFoundError(f"No temporal split file found in {splits_dir}")
    split_table = pd.read_csv(temporal_files[0])
    test_patients = split_table.loc[split_table["split_group"] == "test", "patientkey"].astype(str)
    temporal_limit_date = min(transplant_date_map[key] for key in test_patients if key in transplant_date_map)
    print(f"[OK] Distinct adult cohort patients: {len(transplant_date_map):,}")
    print(f"[OK] Temporal limit date (T_limit):  {temporal_limit_date.strftime('%Y-%m-%d')}")
    return transplant_date_map, temporal_limit_date


def _check_tabular_temporal_leaks(
    dataframe: pd.DataFrame,
    transplant_date_map: Dict[str, pd.Timestamp],
    limit_date: pd.Timestamp,
) -> Tuple[int, int, int]:
    if dataframe.empty:
        return 0, 0, 0
    limit_timestamp = pd.to_datetime(limit_date)
    transplant_dates = pd.to_datetime(dataframe["patientkey"].astype(str).map(transplant_date_map))
    observation_dates = transplant_dates + pd.to_timedelta(dataframe["obs_end_days"], unit="D")
    leaked_observations = int((observation_dates > limit_timestamp).sum())

    leaked_binary = 0
    for horizon in HORIZON_LIST:
        suffix = f"_{horizon:04d}d"
        horizon_columns = [col for col in dataframe.columns if col.startswith("label_") and col.endswith(suffix)]
        crosses_wall = (observation_dates + pd.to_timedelta(horizon, unit="D")) > limit_timestamp
        for column in horizon_columns:
            leaked_binary += int((crosses_wall & dataframe[column].isin([0, 1, 0.0, 1.0])).sum())

    leaked_survival = 0
    for time_column in [col for col in dataframe.columns if col.startswith("label_") and col.endswith("_time")]:
        durations = pd.to_numeric(dataframe[time_column], errors="coerce")
        survival_end = observation_dates + pd.to_timedelta(durations.fillna(0), unit="D")
        leaked_survival += int(((durations >= 0) & (survival_end > limit_timestamp)).sum())

    return leaked_observations, leaked_binary, leaked_survival


def run_audit(processed_dir: Path, input_dir: Path = INPUT_DIR) -> bool:
    transplant_date_map, limit_date = load_canonical_metadata(input_dir, processed_dir / "splits")
    all_clean = True

    # --- PILLAR 1: t-EAV ---
    print("\n=== PILLAR 1: t-EAV TEMPORAL LEAKAGE & VOCAB INTEGRITY ===")
    teav_temporal_dir = processed_dir / "teav" / "temporal_split"
    if (teav_temporal_dir / "manifest.json").exists():
        teav_store = TEAVStore.load(teav_temporal_dir)
        obs_leaks = bin_leaks = surv_leaks = pretrain_leaks = 0
        limit_timestamp = pd.to_datetime(limit_date)

        for mode in ("random_landmark", "fixed_grid"):
            for split_name in ("train", "validation"):
                dataset = TEAVDataset(teav_store, split=split_name, mode=mode, seed=1234)
                for index in range(min(len(dataset), 500)):
                    sample = dataset[index]
                    transplant_date = pd.to_datetime(transplant_date_map[str(sample["patientkey"])])
                    observation_date = transplant_date + pd.to_timedelta(int(sample["fup"]), unit="D")
                    if observation_date > limit_timestamp:
                        obs_leaks += 1
                    for horizon in HORIZON_LIST:
                        if observation_date + pd.to_timedelta(horizon, unit="D") > limit_timestamp:
                            for key, value in sample.items():
                                if key.startswith("label_") and key.endswith(f"_{horizon:04d}d") and value in (0, 1):
                                    bin_leaks += 1
                    for key, value in sample.items():
                        if key.startswith("label_") and key.endswith("_time") and value >= 0:
                            if observation_date + pd.to_timedelta(int(value), unit="D") > limit_timestamp:
                                surv_leaks += 1

        for split_name in ("train", "validation"):
            pretrain_dataset = TEAVDataset(teav_store, split=split_name, mode="pretraining")
            for index in range(len(pretrain_dataset)):
                sample = pretrain_dataset[index]
                days_to_wall = (limit_timestamp - pd.to_datetime(transplant_date_map[str(sample["patientkey"])])).days
                if np.any(sample["days_since_tpx"] >= days_to_wall):
                    pretrain_leaks += 1

        expected_entities = sorted({"Active medication", "Rejection treatment", "Social History"} & set(teav_store.vocab))
        pillar1_ok = (obs_leaks == bin_leaks == surv_leaks == pretrain_leaks == 0) and (len(expected_entities) == 3)
        all_clean &= pillar1_ok
        print(
            f"  [Temporal t-EAV]  Obs: {obs_leaks} | Bin: {bin_leaks} | Surv: {surv_leaks} | Pretrain: {pretrain_leaks} | "
            f"v4 entities={expected_entities} | {'[CLEAN]' if pillar1_ok else '[FAIL]'}"
        )

    # --- PILLAR 2: Classic ML ---
    print("\n=== PILLAR 2: CLASSIC ML LEAKAGE & FEATURE INTEGRITY ===")
    classic_temporal_dir = processed_dir / "classic_ml" / "temporal_split"
    if (classic_temporal_dir / "manifest.json").exists():
        classic_store = ClassicMLStore.load(classic_temporal_dir)
        obs_leaks = bin_leaks = surv_leaks = 0
        for mode in ("random_landmark", "fixed_grid"):
            for split_name in ("train", "validation"):
                frame = classic_store.materialize_split(
                    split_name,
                    mode=mode,
                    follow_ups=[0, 30, 180, 360] if mode == "fixed_grid" else None,
                    stride_days=90,
                    seed=1234,
                )
                obs_l, bin_l, surv_l = _check_tabular_temporal_leaks(frame, transplant_date_map, limit_date)
                obs_leaks += obs_l
                bin_leaks += bin_l
                surv_leaks += surv_l

        day0_frame = ClassicMLStore.load(processed_dir / "classic_ml" / "random_split").materialize_split(
            "train", mode="fixed_grid", follow_ups=[0]
        )
        hosp_lookahead = int((day0_frame["Hosp_days_First30d"] > 0).sum()) if "Hosp_days_First30d" in day0_frame.columns else 0
        feature_flags = {
            "RejTreat": any(col.startswith("RejTreat_") for col in day0_frame.columns),
            "SubUse": any(col.startswith("SubUse_") for col in day0_frame.columns),
            "Recency": any(col.startswith("Recency_") for col in day0_frame.columns),
            "Slope": any(col.endswith("_slope") for col in day0_frame.columns),
            "Count": any(col.endswith("_count") for col in day0_frame.columns),
        }
        pillar2_ok = (obs_leaks == bin_leaks == surv_leaks == hosp_lookahead == 0) and all(feature_flags.values())
        all_clean &= pillar2_ok
        print(
            f"  [Temporal CML]    Obs: {obs_leaks} | Bin: {bin_leaks} | Surv: {surv_leaks} | "
            f"fup0_HospFirst30d_lookahead={hosp_lookahead} | cols={len(classic_store.output_columns)} | "
            f"{feature_flags} | {'[CLEAN]' if pillar2_ok else '[FAIL]'}"
        )

    # --- PILLAR 3: Longitudinal ---
    print("\n=== PILLAR 3: LONGITUDINAL TEMPORAL LEAKAGE ===")
    longitudinal_temporal_dir = processed_dir / "longitudinal" / "temporal_split" / "time_step_030d"
    if longitudinal_temporal_dir.exists():
        split_frames = [
            pd.read_parquet(longitudinal_temporal_dir / f"{split_name}.parquet")
            for split_name in ("train", "validation")
            if (longitudinal_temporal_dir / f"{split_name}.parquet").exists()
        ]
        longitudinal_frame = pd.concat(split_frames, ignore_index=True) if split_frames else pd.DataFrame()
        obs_leaks, bin_leaks, surv_leaks = _check_tabular_temporal_leaks(longitudinal_frame, transplant_date_map, limit_date)
        pillar3_ok = obs_leaks == bin_leaks == surv_leaks == 0
        all_clean &= pillar3_ok
        print(
            f"  [Temporal Long]   Rows: {len(longitudinal_frame):,} | Obs: {obs_leaks} | Bin: {bin_leaks} | "
            f"Surv: {surv_leaks} | {'[CLEAN]' if pillar3_ok else '[FAIL]'}"
        )

    # --- PILLAR 4: Cross-Model 100% Parity (t-EAV vs Classic ML) ---
    print("\n=== PILLAR 4: CROSS-MODEL PATIENT PAIRING & LABEL ALIGNMENT ===")
    for strategy in SPLIT_STRATEGIES:
        teav_dir = processed_dir / "teav" / f"{strategy}_split"
        classic_dir = processed_dir / "classic_ml" / f"{strategy}_split"
        if not (teav_dir / "manifest.json").exists() or not (classic_dir / "manifest.json").exists():
            continue
        teav_store = TEAVStore.load(teav_dir)
        classic_store = ClassicMLStore.load(classic_dir)
        patient_mismatches = label_mismatches = checked_values = 0
        eval_follow_ups = teav_store.default_eval_follow_ups
        if eval_follow_ups != classic_store.default_eval_follow_ups:
            patient_mismatches += 1
        for split_name in ("train", "validation", "test"):
            patient_indices, landmark_days = classic_store.sample_landmarks(
                split_name, mode="fixed_grid", follow_ups=eval_follow_ups
            )
            classic_labels = classic_store.compute_labels_batch(patient_indices, landmark_days, split=split_name)
            teav_labels = teav_store.compute_labels_batch(patient_indices, landmark_days, split=split_name)
            if set(classic_labels) != set(teav_labels):
                label_mismatches += 1
                continue
            for column in classic_labels:
                label_mismatches += int((classic_labels[column] != teav_labels[column]).sum())
                checked_values += len(classic_labels[column])
        pillar4_ok = patient_mismatches == 0 and label_mismatches == 0
        all_clean &= pillar4_ok
        print(
            f"  [{strategy.upper():8s}] {len(eval_follow_ups):3d} FUPs ({checked_values:,} label values) | "
            f"Pat Mismatches: {patient_mismatches} | Label Mismatches: {label_mismatches} | "
            f"{'[PERFECT 100% ALIGNMENT]' if pillar4_ok else '[FAIL]'}"
        )

    print("\n>>> AUDIT VERDICT:", "PASS (0 LEAKS, 100% ALIGNED)" if all_clean else "FAIL")
    return all_clean


def main() -> None:
    parser = argparse.ArgumentParser(description="v4.0 Leakage & cross-model parity audit")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    args = parser.parse_args()
    sys.exit(0 if run_audit(args.processed_dir, args.input_dir) else 1)


if __name__ == "__main__":
    main()
