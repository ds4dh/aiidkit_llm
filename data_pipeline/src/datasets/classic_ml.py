"""
Portable Classic ML Index Store (``v4.0/classic_ml``).

Serializes each split strategy's ``TabularFeatureEngine`` and ``LabelEngine``
indexes once into compact, dependency-free files (~6.6 MB per split):
  - ``manifest.json``  — master schema, categorical mappings, windows, horizons, eval landmarks
  - ``cohort.parquet`` — per-patient metadata, censor/event days, temporal cutoffs
  - ``static.parquet`` — pre-encoded static & serology features
  - ``indexes.npz``    — compressed NumPy prefix-sum, interval, and event-key arrays
  - ``features.json``  — human-readable categorical code mappings

Delegates feature computation to ``src.core.tabular_engine.extract_feature_columns``
and label computation to ``src.core.labels.compute_landmark_labels`` (zero duplication).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.core.constants import (
    CLASSIC_ML_FEATURE_CONFIG,
    FOLLOW_UP_LIST,
    GROUP_TO_CATEGORY,
    HORIZON_LIST,
    MIN_TEST_SAMPLES,
    PATHOGEN_GROUPS,
)
from src.core.labels import (
    INFECTION_CATEGORIES,
    LabelEngine,
    compute_landmark_labels,
    sample_landmarks as sample_split_landmarks,
)
from src.core.store import STCSStore
from src.core.tabular_engine import (
    IntervalIndex,
    NumericSeriesIndex,
    TabularFeatureEngine,
    compute_master_schema,
    extract_feature_columns,
    is_binary_column,
)

FORMAT_VERSION = "stcs_dynamic_classic_ml_v1"


def _encode_static_table(static_table: pd.DataFrame, mappings: Dict[str, Dict[int, Any]]) -> pd.DataFrame:
    """Pre-encode static columns to numeric/categorical codes for portable Parquet storage."""
    encoded = static_table.copy()
    for column in list(encoded.columns):
        if column in mappings:
            ordered_labels = [label for _, label in sorted(mappings[column].items())]
            encoded[column] = pd.Categorical(encoded[column], categories=ordered_labels, ordered=True).codes.astype(np.int32)
        elif encoded[column].dtype == object or str(encoded[column].dtype) in ("string", "str"):
            numeric_series = pd.to_numeric(encoded[column], errors="coerce")
            if numeric_series.notna().sum() > 0 or encoded[column].isna().all():
                encoded[column] = numeric_series.astype(np.float64)
            else:
                encoded = encoded.drop(columns=[column])
        else:
            encoded[column] = pd.to_numeric(encoded[column], errors="coerce").astype(np.float64)
    return encoded


class ClassicMLStore:
    """Portable single-copy Classic ML store for on-the-fly landmark materialization."""

    def __init__(
        self,
        manifest: Dict[str, Any],
        cohort_table: pd.DataFrame,
        static_table: pd.DataFrame,
        arrays: Dict[str, np.ndarray],
    ):
        self.manifest = manifest
        self.cohort_table = cohort_table
        self.static_table = static_table
        self.arrays = arrays

        self.strategy: str = str(manifest["strategy"])
        self.limit_date: Optional[pd.Timestamp] = (
            pd.to_datetime(manifest["limit_date"]) if manifest.get("limit_date") else None
        )
        self.output_columns: List[str] = [col for col in manifest["master_columns"] if col != "split_group"]
        self.horizons: List[int] = [int(horizon) for horizon in manifest["horizons"]]
        self.default_eval_follow_ups: List[int] = [int(day) for day in manifest["default_eval_fups"]]
        self.feature_config: Mapping[str, Any] = manifest.get("feature_config") or CLASSIC_ML_FEATURE_CONFIG
        windows_cfg = self.feature_config.get("windows", CLASSIC_ML_FEATURE_CONFIG["windows"])
        self.post_transplant_days: List[int] = [
            int(day) for day in manifest.get("aggr_post_tpx_days", windows_cfg["post_transplant_days"])
        ]
        self.pre_observation_days: List[int] = [
            int(day) for day in manifest.get("aggr_pre_obs_days", windows_cfg["pre_observation_days"])
        ]
        self.include_cumulative: bool = bool(
            manifest.get("include_cumulative_window", windows_cfg["include_cumulative"])
        )

        self.patient_keys = cohort_table["patientkey"].astype(str).to_numpy()
        self.patient_ids = cohort_table["patid"].astype(str).to_numpy()
        self.splits = cohort_table["split_group"].astype(str).to_numpy()
        self.censor_days = cohort_table["censor_day"].to_numpy(dtype=np.int64)
        self.death_days = cohort_table["death_day"].to_numpy(dtype=np.int64)
        self.graft_loss_days = cohort_table["graft_loss_day"].to_numpy(dtype=np.int64)
        self.birth_years = cohort_table["yob"].to_numpy(dtype=np.float64)
        self.transplant_years = cohort_table["tpx_year"].to_numpy(dtype=np.float64)
        self.hospital_start_days = cohort_table["hosp_start_day"].to_numpy(dtype=np.float64)
        self.hospital_stop_days = cohort_table["hosp_stop_day"].to_numpy(dtype=np.float64)
        self.max_allowed_follow_up = cohort_table["max_allowed_fup"].to_numpy(dtype=np.int64)
        self.days_to_limit = cohort_table["days_to_limit"].to_numpy(dtype=np.int64)

        self._numeric_groups: Dict[str, Dict[str, NumericSeriesIndex]] = {}
        for group_name, series_names in manifest["numeric_series_keys"].items():
            group_map: Dict[str, NumericSeriesIndex] = {}
            for index, name in enumerate(series_names):
                prefix = f"num_{group_name}_{index}"
                series_index = NumericSeriesIndex.__new__(NumericSeriesIndex)
                series_index.keys = arrays[f"{prefix}_keys"]
                series_index.days = arrays[f"{prefix}_days"]
                series_index.values = arrays[f"{prefix}_vals"]
                series_index.cumsum = arrays[f"{prefix}_cumsum"]
                series_index.cumsum_squared = arrays[f"{prefix}_cumsum_sq"]
                group_map[name] = series_index
            self._numeric_groups[group_name] = group_map

        self._interval_groups: Dict[str, Dict[str, IntervalIndex]] = {}
        for group_name, interval_names in manifest["interval_keys"].items():
            group_map_iv: Dict[str, IntervalIndex] = {}
            for index, name in enumerate(interval_names):
                prefix = f"iv_{group_name}_{index}"
                interval_index = IntervalIndex.__new__(IntervalIndex)
                interval_index.keys = arrays[f"{prefix}_keys"]
                interval_index.patient_indices = arrays[f"{prefix}_p_idx"]
                interval_index.prefix_max_stop = arrays[f"{prefix}_pmax"]
                group_map_iv[name] = interval_index
            self._interval_groups[group_name] = group_map_iv

        self._event_groups: Dict[str, Dict[str, np.ndarray]] = {
            group_name: {name: arrays[f"ev_{group_name}_{index}"] for index, name in enumerate(event_names)}
            for group_name, event_names in manifest["event_keys"].items()
        }

        # Map serialized label event groups into canonical ``compute_landmark_labels`` keys
        label_misc = self._event_groups["lbl_misc"]
        self._label_event_keys: Dict[str, np.ndarray] = {
            "sig_inf_all": label_misc["sig_inf_all"],
            "gl_event_keys": label_misc["gl"],
            "death_event_keys": label_misc["death"],
        }
        for category in INFECTION_CATEGORIES:
            self._label_event_keys[f"sig_inf_cat__{category}"] = self._event_groups["lbl_cat"][category]
            self._label_event_keys[f"sig_inf_unk__{category}"] = self._event_groups["lbl_unk"][category]
        for group_id in manifest["pathogen_groups"]:
            self._label_event_keys[f"sig_inf_grp_bin__{group_id}"] = self._event_groups["lbl_grp_bin"][group_id]
            self._label_event_keys[f"sig_inf_grp_surv__{group_id}"] = self._event_groups["lbl_grp_surv"][group_id]

    @classmethod
    def from_store(
        cls,
        store: STCSStore,
        tabular_engine: TabularFeatureEngine,
        label_engine: LabelEngine,
        split_map: Dict[str, str],
        strategy: str,
        limit_date: Optional[pd.Timestamp] = None,
        follow_up_list: Sequence[Optional[int]] = FOLLOW_UP_LIST,
        horizons: Sequence[int] = HORIZON_LIST,
        min_test_samples: int = MIN_TEST_SAMPLES,
        master_schema: Optional[Dict[str, Any]] = None,
        feature_config: Mapping[str, Any] = CLASSIC_ML_FEATURE_CONFIG,
    ) -> "ClassicMLStore":
        """Build a portable ``ClassicMLStore`` for one split strategy (with train-only med imputation)."""
        windows_cfg = feature_config["windows"]
        include_cumulative = bool(windows_cfg["include_cumulative"])
        post_days = [int(day) for day in windows_cfg["post_transplant_days"]]
        pre_days = [int(day) for day in windows_cfg["pre_observation_days"]]
        sorted_follow_ups = sorted(int(day) for day in follow_up_list if day is not None)
        horizon_list = [int(horizon) for horizon in horizons]

        train_patient_keys = {key for key, split in split_map.items() if split == "train"}
        tabular_engine.rebuild_medication_indexes(train_patient_keys=train_patient_keys)

        if master_schema is None:
            master_schema = compute_master_schema(
                store,
                tabular_engine,
                label_engine,
                sorted_follow_ups,
                horizon_list,
                post_transplant_days=post_days,
                pre_observation_days=pre_days,
                include_cumulative=include_cumulative,
                feature_config=feature_config,
            )

        cohort_table, _, eval_follow_ups, _ = store.build_split_cohort_metadata(
            split_map=split_map,
            strategy=strategy,
            limit_date=limit_date,
            follow_up_list=follow_up_list,
            min_test_samples=min_test_samples,
        )
        encoded_static = _encode_static_table(tabular_engine.static_table, master_schema["mappings"])

        arrays: Dict[str, np.ndarray] = {}
        numeric_series_keys: Dict[str, List[str]] = {}
        for group_name, series_map in tabular_engine.numeric_groups.items():
            names = list(series_map.keys())
            numeric_series_keys[group_name] = names
            for index, name in enumerate(names):
                series = series_map[name]
                prefix = f"num_{group_name}_{index}"
                arrays[f"{prefix}_keys"] = series.keys
                arrays[f"{prefix}_days"] = series.days
                arrays[f"{prefix}_vals"] = series.values
                arrays[f"{prefix}_cumsum"] = series.cumsum
                arrays[f"{prefix}_cumsum_sq"] = series.cumsum_squared

        interval_keys: Dict[str, List[str]] = {}
        for group_name, interval_map in tabular_engine.interval_groups.items():
            names = list(interval_map.keys())
            interval_keys[group_name] = names
            for index, name in enumerate(names):
                interval = interval_map[name]
                prefix = f"iv_{group_name}_{index}"
                arrays[f"{prefix}_keys"] = interval.keys
                arrays[f"{prefix}_p_idx"] = interval.patient_indices
                arrays[f"{prefix}_pmax"] = interval.prefix_max_stop

        event_groups_to_serialize = {
            **tabular_engine.event_groups,
            "lbl_misc": {
                "sig_inf_all": label_engine.event_keys["sig_inf_all"],
                "gl": label_engine.event_keys["gl_event_keys"],
                "death": label_engine.event_keys["death_event_keys"],
            },
            "lbl_cat": {cat: label_engine.event_keys[f"sig_inf_cat__{cat}"] for cat in INFECTION_CATEGORIES},
            "lbl_unk": {cat: label_engine.event_keys[f"sig_inf_unk__{cat}"] for cat in INFECTION_CATEGORIES},
            "lbl_grp_bin": {gid: label_engine.event_keys[f"sig_inf_grp_bin__{gid}"] for gid in PATHOGEN_GROUPS},
            "lbl_grp_surv": {gid: label_engine.event_keys[f"sig_inf_grp_surv__{gid}"] for gid in PATHOGEN_GROUPS},
        }
        event_keys: Dict[str, List[str]] = {}
        for group_name, event_map in event_groups_to_serialize.items():
            names = list(event_map.keys())
            event_keys[group_name] = names
            for index, name in enumerate(names):
                arrays[f"ev_{group_name}_{index}"] = np.asarray(event_map[name], dtype=np.int64)

        runtime_feature_config = {
            section: feature_config[section]
            for section in ("windows", "numeric_series", "events", "recency")
            if section in feature_config
        }
        manifest = {
            "format": FORMAT_VERSION,
            "strategy": strategy,
            "limit_date": pd.to_datetime(limit_date).strftime("%Y-%m-%d") if limit_date is not None else None,
            "master_columns": master_schema["columns"],
            "categorical_mappings": {
                column: {str(code): str(label) for code, label in mapping.items()}
                for column, mapping in master_schema["mappings"].items()
            },
            "horizons": horizon_list,
            "default_eval_fups": eval_follow_ups,
            "aggr_post_tpx_days": post_days,
            "aggr_pre_obs_days": pre_days,
            "include_cumulative_window": include_cumulative,
            "feature_config": runtime_feature_config,
            "pathogen_groups": list(PATHOGEN_GROUPS.keys()),
            "group_to_category": dict(GROUP_TO_CATEGORY),
            "numeric_series_keys": numeric_series_keys,
            "interval_keys": interval_keys,
            "event_keys": event_keys,
        }
        return cls(manifest=manifest, cohort_table=cohort_table, static_table=encoded_static, arrays=arrays)

    def save(self, output_dir: str | Path) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "manifest.json").write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")
        (output_dir / "features.json").write_text(json.dumps(self.manifest["categorical_mappings"], indent=2), encoding="utf-8")
        self.cohort_table.to_parquet(output_dir / "cohort.parquet", index=False)
        self.static_table.to_parquet(output_dir / "static.parquet", index=False)
        np.savez_compressed(output_dir / "indexes.npz", **self.arrays)
        return output_dir

    @classmethod
    def load(cls, store_dir: str | Path) -> "ClassicMLStore":
        store_path = Path(store_dir)
        manifest = json.loads((store_path / "manifest.json").read_text(encoding="utf-8"))
        cohort_table = pd.read_parquet(store_path / "cohort.parquet")
        static_table = pd.read_parquet(store_path / "static.parquet")
        with np.load(store_path / "indexes.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        return cls(manifest=manifest, cohort_table=cohort_table, static_table=static_table, arrays=arrays)

    def sample_landmarks(
        self,
        split: str,
        mode: str = "fixed_grid",
        follow_ups: Optional[Sequence[int]] = None,
        stride_days: int = 30,
        max_follow_up_cap: int = 3600,
        seed: int = 1234,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return leak-free ``(patient_indices, landmark_days)`` arrays for ``split``."""
        grid = list(follow_ups) if follow_ups is not None else self.default_eval_follow_ups
        return sample_split_landmarks(
            splits=self.splits,
            max_allowed_follow_up=self.max_allowed_follow_up,
            split=split,
            mode=mode,
            fixed_follow_ups=grid,
            stride_days=stride_days,
            max_follow_up_cap=max_follow_up_cap,
            seed=seed,
        )

    def compute_labels_batch(
        self,
        patient_indices: np.ndarray,
        landmark_days: np.ndarray,
        split: str,
    ) -> Dict[str, np.ndarray]:
        """Compute all binary & survival labels with strict temporal freeze."""
        limit_days = (
            self.days_to_limit
            if (self.strategy == "temporal" and self.limit_date is not None and split in ("train", "validation"))
            else None
        )
        return compute_landmark_labels(
            patient_indices=patient_indices,
            landmark_days=landmark_days,
            censor_days=self.censor_days,
            death_days=self.death_days,
            graft_loss_days=self.graft_loss_days,
            event_keys=self._label_event_keys,
            horizons=self.horizons,
            pathogen_groups=self.manifest["pathogen_groups"],
            group_to_category=self.manifest["group_to_category"],
            prefixed=True,
            days_to_limit=limit_days,
        )

    def materialize_split(
        self,
        split: str,
        mode: str = "fixed_grid",
        follow_ups: Optional[Sequence[int]] = None,
        stride_days: int = 30,
        max_follow_up_cap: int = 3600,
        seed: int = 1234,
    ) -> pd.DataFrame:
        """Sample landmarks for ``split`` and materialize the complete tabular DataFrame."""
        patient_indices, landmark_days = self.sample_landmarks(
            split, mode, follow_ups, stride_days, max_follow_up_cap, seed
        )
        row_count = len(patient_indices)
        if row_count == 0:
            empty_frame = pd.DataFrame(columns=self.output_columns)
            empty_frame["__fup__"] = np.empty(0, dtype=np.int64)
            return empty_frame

        columns = {
            "patientid": self.patient_ids[patient_indices],
            "patientkey": self.patient_keys[patient_indices],
            "obs_end_days": landmark_days,
        }
        columns.update(
            extract_feature_columns(
                patient_indices=patient_indices,
                landmark_days=landmark_days,
                static_table=self.static_table,
                birth_years=self.birth_years,
                transplant_years=self.transplant_years,
                hospital_start_days=self.hospital_start_days,
                hospital_stop_days=self.hospital_stop_days,
                numeric_groups=self._numeric_groups,
                interval_groups=self._interval_groups,
                event_groups=self._event_groups,
                include_cumulative=self.include_cumulative,
                post_transplant_days=self.post_transplant_days,
                pre_observation_days=self.pre_observation_days,
                drop_all_missing=False,
                feature_config=self.feature_config,
            )
        )
        columns.update(self.compute_labels_batch(patient_indices, landmark_days, split=split))

        ordered = {
            column: (
                columns[column]
                if column in columns
                else np.zeros(row_count, dtype=np.int8)
                if is_binary_column(column)
                else np.zeros(row_count, dtype=np.int32)
                if column.endswith("_count")
                else np.full(row_count, -100, dtype=np.int64)
                if column.startswith("label_")
                else np.full(row_count, np.nan, dtype=np.float64)
            )
            for column in self.output_columns
        }
        dataframe = pd.DataFrame(ordered)
        dataframe["__fup__"] = landmark_days.astype(np.int64)
        return dataframe
