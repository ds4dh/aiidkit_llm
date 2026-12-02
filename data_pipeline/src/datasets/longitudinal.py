"""
Longitudinal Rolling-Window Panel Builder (``v4.0/longitudinal``).

Builds a 30-day rolling panel across all cohort patients with multi-scale
pre-observation windows (30d and 90d), train-split-only medication stop-day
imputation, and all binary horizon + 27 survival endpoints.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.core.constants import HORIZON_LIST, LONGITUDINAL_PRE_OBS_DAYS, MAX_FOLLOW_UP_YEARS
from src.core.labels import LabelEngine, apply_temporal_mask_tabular
from src.core.store import STCSStore
from src.core.tabular_engine import TabularFeatureEngine, sanitize_and_reorder, save_split_parquets


class LongitudinalBuilder:
    """Vectorized rolling-window longitudinal dataset builder."""

    def __init__(
        self,
        store: STCSStore,
        tabular_engine: Optional[TabularFeatureEngine] = None,
        label_engine: Optional[LabelEngine] = None,
        step_size_days: int = 30,
        pre_observation_days: List[int] = LONGITUDINAL_PRE_OBS_DAYS,
        max_follow_up_days: int = MAX_FOLLOW_UP_YEARS * 365,
    ):
        self.store = store
        self.tabular_engine = tabular_engine or TabularFeatureEngine(store)
        self.label_engine = label_engine or LabelEngine(store)
        self.step_size_days = int(step_size_days)
        self.pre_observation_days = list(pre_observation_days)
        self.max_follow_up_days = int(max_follow_up_days)

    def build(
        self,
        horizons: List[int] = HORIZON_LIST,
        reference_schema: Optional[Dict[str, Any]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Dict[int, Any]]]:
        censor_days = self.store.censor_days_longitudinal
        patient_chunks, step_chunks, landmark_chunks = [], [], []
        for patient_index in range(self.store.patient_count):
            end_day = min(int(censor_days[patient_index]), self.max_follow_up_days)
            if end_day < 0:
                continue
            landmarks = np.arange(0, end_day + 1, self.step_size_days, dtype=np.int64)
            patient_chunks.append(np.full(len(landmarks), patient_index, dtype=np.int64))
            step_chunks.append(np.arange(len(landmarks), dtype=np.int64))
            landmark_chunks.append(landmarks)

        if not patient_chunks:
            return pd.DataFrame(), {}

        patient_indices = np.concatenate(patient_chunks)
        time_steps = np.concatenate(step_chunks)
        landmark_days = np.concatenate(landmark_chunks)

        features = self.tabular_engine.extract_features(
            patient_indices,
            landmark_days,
            include_cumulative=False,
            post_transplant_days=[],
            pre_observation_days=self.pre_observation_days,
        )
        metadata = pd.DataFrame({
            "patientkey": self.store.cohort_table["patientkey"].iloc[patient_indices].to_numpy(),
            "patientid": self.store.cohort_table["patid"].iloc[patient_indices].to_numpy(),
            "time_step": time_steps,
            "obs_end_days": landmark_days,
            "split_group": np.full(len(patient_indices), None, dtype=object),
        })
        labels = self.label_engine.compute_labels(
            patient_indices, landmark_days, horizons, censor_mode="longitudinal", prefixed=True
        )

        cleaned, mappings = sanitize_and_reorder(
            pd.concat([metadata, features, pd.DataFrame(labels)], axis=1),
            reference_schema=reference_schema,
        )
        if not cleaned.empty:
            cleaned = cleaned.sort_values(["patientkey", "time_step"]).reset_index(drop=True)
        return cleaned, mappings

    def build_and_save_all(
        self,
        output_dir: str | Path,
        split_strategies: List[str],
        horizons: List[int] = HORIZON_LIST,
        splits_dir: Optional[str | Path] = None,
        load_splits: bool = True,
    ) -> Dict[str, int]:
        output_dir = Path(output_dir)
        transplant_date_map = self.store.cohort_table.set_index("patientkey")["tpx_date"].to_dict()
        step_subdir = f"time_step_{self.step_size_days:03d}d"

        saved_splits, total_rows, reference_schema = 0, 0, None
        for strategy in split_strategies:
            split_map, limit_date = self.store.assign_splits(
                strategy=strategy,
                save_dir=None if load_splits else splits_dir,
                load_dir=splits_dir if load_splits else None,
            )
            train_patient_keys = {key for key, split in split_map.items() if split == "train"}
            self.tabular_engine.rebuild_medication_indexes(train_patient_keys=train_patient_keys)

            panel, mappings = self.build(horizons=horizons, reference_schema=reference_schema)
            if panel.empty:
                continue
            if reference_schema is None:
                reference_schema = {"columns": panel.columns.tolist(), "mappings": mappings}
            total_rows = len(panel)

            panel_with_split = panel.copy()
            panel_with_split["split_group"] = panel_with_split["patientkey"].astype(str).map(split_map)
            if strategy == "temporal" and limit_date is not None:
                panel_with_split = apply_temporal_mask_tabular(
                    panel_with_split, transplant_date_map, limit_date, horizons
                )

            save_dir = output_dir / f"{strategy}_split" / step_subdir
            save_dir.mkdir(parents=True, exist_ok=True)
            if mappings:
                formatted_mappings = {
                    column: {str(code): str(label) for code, label in mapping.items()}
                    for column, mapping in mappings.items()
                }
                (save_dir / "categorical_mappings.json").write_text(
                    json.dumps(formatted_mappings, indent=4), encoding="utf-8"
                )
            save_split_parquets(panel_with_split, save_dir)
            saved_splits += 1

        return {"saved": saved_splits, "rows": total_rows}
