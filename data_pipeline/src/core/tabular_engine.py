"""
Shared Vectorized Tabular Feature Engine (used by both ``classic_ml`` and ``longitudinal``).

Pre-indexes every STCS clinical stream ONCE using:
  - ``NumericSeriesIndex``: prefix-sum & binary-search window stats (mean, last, min, max, std, delta, slope/30d).
  - ``IntervalIndex``: prefix-max interval tree for O(log K) medication overlap checks.
  - Composite int64 event keys for O(log K) presence, count, and recency queries.

Both ``TabularFeatureEngine`` and portable ``ClassicMLStore`` call the exact same
``extract_feature_columns`` function — zero duplicated feature-extraction logic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from src.core.constants import (
    BANFF_SCORE_COLUMNS,
    CLASSIC_ML_FEATURE_CONFIG,
    HORIZON_LIST,
    MED_MAPPING,
)
from src.core.labels import (
    DAY_OFFSET,
    KEY_STRIDE,
    LabelEngine,
    encode_sorted_keys,
    has_event_in_window,
)
from src.core.store import STCSStore

BINARY_FEATURE_PREFIXES = (
    "Med_", "MedCat_", "Inf_", "Rej_", "RejTreat_", "Comorb_", "OrgEv_",
    "Hosp_inpatient_", "Immu_AntiHLA_", "Immu_cm_", "Immu_t_", "Immu_b_", "SubUse_",
)


def is_binary_column(column_name: str) -> bool:
    if column_name.endswith("_count") or column_name.startswith("Recency_"):
        return False
    return any(column_name.startswith(prefix) for prefix in BINARY_FEATURE_PREFIXES)


def _encode_event_keys_multiset(patient_indices: np.ndarray, event_days: np.ndarray) -> np.ndarray:
    """Sorted composite keys preserving duplicate events on the same day (for exact counts)."""
    if len(patient_indices) == 0:
        return np.empty(0, dtype=np.int64)
    keys = patient_indices.astype(np.int64) * KEY_STRIDE + (event_days.astype(np.int64) + DAY_OFFSET)
    return np.sort(keys, kind="mergesort")


def count_events_in_window(
    sorted_keys: np.ndarray, patient_indices: np.ndarray, window_start: np.ndarray, window_end: np.ndarray
) -> np.ndarray:
    """Vectorized event count inside [window_start, window_end] inclusive."""
    count = len(patient_indices)
    if len(sorted_keys) == 0 or count == 0:
        return np.zeros(count, dtype=np.int32)
    lower_key = patient_indices.astype(np.int64) * KEY_STRIDE + (window_start.astype(np.int64) + DAY_OFFSET)
    upper_key = patient_indices.astype(np.int64) * KEY_STRIDE + (window_end.astype(np.int64) + DAY_OFFSET)
    left_pos = np.searchsorted(sorted_keys, lower_key, side="left")
    right_pos = np.searchsorted(sorted_keys, upper_key, side="right")
    return np.where(window_start <= window_end, np.maximum(0, right_pos - left_pos), 0).astype(np.int32)


def days_since_last_event(
    sorted_keys: np.ndarray, patient_indices: np.ndarray, landmark_days: np.ndarray
) -> np.ndarray:
    """Days elapsed since the most recent event at or before ``landmark_days`` (NaN if none)."""
    count = len(patient_indices)
    elapsed = np.full(count, np.nan, dtype=np.float64)
    if len(sorted_keys) == 0 or count == 0:
        return elapsed
    patient_floor = patient_indices.astype(np.int64) * KEY_STRIDE
    upper_key = patient_indices.astype(np.int64) * KEY_STRIDE + (landmark_days.astype(np.int64) + DAY_OFFSET)
    positions = np.searchsorted(sorted_keys, upper_key, side="right") - 1
    in_bounds = positions >= 0
    safe_positions = np.where(in_bounds, positions, 0)
    matched = in_bounds & (sorted_keys[safe_positions] >= patient_floor)
    last_event_day = (sorted_keys[safe_positions] % KEY_STRIDE) - DAY_OFFSET
    elapsed[matched] = (landmark_days[matched] - last_event_day[matched]).astype(np.float64)
    return elapsed


class NumericSeriesIndex:
    """Prefix-sum indexed numeric time series for fast O(log K) window aggregations."""

    def __init__(self, patient_indices: np.ndarray, event_days: np.ndarray, values: np.ndarray):
        if len(patient_indices) == 0:
            self.keys = np.empty(0, dtype=np.int64)
            self.days, self.values = np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
            self.cumsum, self.cumsum_squared = np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.float64)
            return
        keys = patient_indices.astype(np.int64) * KEY_STRIDE + (event_days.astype(np.int64) + DAY_OFFSET)
        sort_order = np.argsort(keys, kind="mergesort")
        self.keys = keys[sort_order]
        self.days = event_days[sort_order].astype(np.float64)
        self.values = values[sort_order].astype(np.float64)
        self.cumsum = np.concatenate(([0.0], np.cumsum(self.values)))
        self.cumsum_squared = np.concatenate(([0.0], np.cumsum(self.values * self.values)))

    def days_since_last(self, patient_indices: np.ndarray, landmark_days: np.ndarray) -> np.ndarray:
        return days_since_last_event(self.keys, patient_indices, landmark_days)

    def query(
        self, patient_indices: np.ndarray, window_start_exclusive: np.ndarray, window_end_inclusive: np.ndarray, stats: Tuple[str, ...] = ("mean",)
    ) -> Dict[str, np.ndarray]:
        row_count = len(patient_indices)
        results = {stat_name: np.full(row_count, np.nan, dtype=np.float64) for stat_name in stats}
        if len(self.keys) == 0 or row_count == 0:
            return results

        lower_key = patient_indices.astype(np.int64) * KEY_STRIDE + (window_start_exclusive.astype(np.int64) + 1 + DAY_OFFSET)
        upper_key = patient_indices.astype(np.int64) * KEY_STRIDE + (window_end_inclusive.astype(np.int64) + DAY_OFFSET)
        left_pos = np.searchsorted(self.keys, lower_key, side="left")
        right_pos = np.searchsorted(self.keys, upper_key, side="right")
        window_counts = right_pos - left_pos
        has_values = (window_start_exclusive < window_end_inclusive) & (window_counts > 0)
        if not has_values.any():
            return results

        active_rows = np.flatnonzero(has_values)
        active_left, active_right = left_pos[active_rows], right_pos[active_rows]
        active_counts = window_counts[active_rows].astype(np.float64)

        if "mean" in stats:
            results["mean"][active_rows] = (self.cumsum[active_right] - self.cumsum[active_left]) / active_counts
        if "last" in stats:
            results["last"][active_rows] = self.values[active_right - 1]
        if "delta" in stats:
            multi_rows = active_rows[window_counts[active_rows] >= 2]
            if len(multi_rows) > 0:
                results["delta"][multi_rows] = self.values[right_pos[multi_rows] - 1] - self.values[left_pos[multi_rows]]
        if "std" in stats:
            multi_rows = active_rows[window_counts[active_rows] >= 2]
            if len(multi_rows) > 0:
                left_m, right_m = left_pos[multi_rows], right_pos[multi_rows]
                count_m = window_counts[multi_rows].astype(np.float64)
                sum_values = self.cumsum[right_m] - self.cumsum[left_m]
                sum_squares = self.cumsum_squared[right_m] - self.cumsum_squared[left_m]
                results["std"][multi_rows] = np.sqrt(np.maximum(0.0, (sum_squares - (sum_values * sum_values) / count_m) / (count_m - 1.0)))
        if "min" in stats:
            for row_index, start, end in zip(active_rows, active_left, active_right):
                results["min"][row_index] = self.values[start:end].min()
        if "max" in stats:
            for row_index, start, end in zip(active_rows, active_left, active_right):
                results["max"][row_index] = self.values[start:end].max()
        if "slope" in stats:
            multi_mask = window_counts[active_rows] >= 2
            for row_index, start, end in zip(active_rows[multi_mask], active_left[multi_mask], active_right[multi_mask]):
                days_slice = self.days[start:end]
                centered_days = days_slice - days_slice.mean()
                denominator = float(np.dot(centered_days, centered_days))
                if denominator > 1e-9:
                    values_slice = self.values[start:end]
                    results["slope"][row_index] = (float(np.dot(centered_days, values_slice - values_slice.mean())) / denominator) * 30.0
        return results


class IntervalIndex:
    """Prefix-max interval index answering medication overlap queries in O(log K)."""

    INF_STOP = np.int64(10**9)

    def __init__(self, patient_indices: np.ndarray, start_days: np.ndarray, stop_days_or_inf: np.ndarray):
        if len(patient_indices) == 0:
            self.keys = self.patient_indices = self.prefix_max_stop = np.empty(0, dtype=np.int64)
            return
        keys = patient_indices.astype(np.int64) * KEY_STRIDE + (start_days.astype(np.int64) + DAY_OFFSET)
        sort_order = np.argsort(keys, kind="mergesort")
        self.keys = keys[sort_order]
        self.patient_indices = patient_indices[sort_order].astype(np.int64)
        running_max_stop = stop_days_or_inf[sort_order].astype(np.int64).copy()
        for position in range(1, len(running_max_stop)):
            if self.patient_indices[position] == self.patient_indices[position - 1] and running_max_stop[position - 1] > running_max_stop[position]:
                running_max_stop[position] = running_max_stop[position - 1]
        self.prefix_max_stop = running_max_stop

    def active_in_window(self, patient_indices: np.ndarray, window_start: np.ndarray, window_end: np.ndarray) -> np.ndarray:
        row_count = len(patient_indices)
        if len(self.keys) == 0 or row_count == 0:
            return np.zeros(row_count, dtype=np.int8)
        upper_key = patient_indices.astype(np.int64) * KEY_STRIDE + (window_end.astype(np.int64) + DAY_OFFSET)
        positions = np.searchsorted(self.keys, upper_key, side="right") - 1
        in_bounds = positions >= 0
        safe_positions = np.where(in_bounds, positions, 0)
        is_active = in_bounds & (self.patient_indices[safe_positions] == patient_indices) & (self.prefix_max_stop[safe_positions] > window_start)
        return is_active.astype(np.int8)


def extract_feature_columns(
    *,
    patient_indices: np.ndarray,
    landmark_days: np.ndarray,
    static_table: pd.DataFrame,
    birth_years: np.ndarray,
    transplant_years: np.ndarray,
    hospital_start_days: np.ndarray,
    hospital_stop_days: np.ndarray,
    numeric_groups: Mapping[str, Mapping[str, NumericSeriesIndex]],
    interval_groups: Mapping[str, Mapping[str, IntervalIndex]],
    event_groups: Mapping[str, Mapping[str, np.ndarray]],
    include_cumulative: Optional[bool] = None,
    post_transplant_days: Optional[List[int]] = None,
    pre_observation_days: Optional[List[int]] = None,
    drop_all_missing: bool = False,
    feature_config: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Single canonical tabular feature extractor shared by ``TabularFeatureEngine``
    (longitudinal / schema discovery) and ``ClassicMLStore`` (portable materialization).
    """
    config = feature_config if feature_config is not None else CLASSIC_ML_FEATURE_CONFIG
    windows_cfg = config.get("windows", CLASSIC_ML_FEATURE_CONFIG["windows"])
    numeric_cfg = config.get("numeric_series", CLASSIC_ML_FEATURE_CONFIG["numeric_series"])
    events_cfg = config.get("events", CLASSIC_ML_FEATURE_CONFIG["events"])
    recency_cfg = config.get("recency", CLASSIC_ML_FEATURE_CONFIG["recency"])

    use_cumulative = bool(windows_cfg["include_cumulative"]) if include_cumulative is None else bool(include_cumulative)
    post_days = list(windows_cfg["post_transplant_days"]) if post_transplant_days is None else list(post_transplant_days)
    pre_days = list(windows_cfg["pre_observation_days"]) if pre_observation_days is None else list(pre_observation_days)

    patient_indices = np.asarray(patient_indices, dtype=np.int64)
    landmark_days = np.asarray(landmark_days, dtype=np.int64)
    row_count = len(patient_indices)

    windows: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if use_cumulative:
        windows["All"] = (np.full(row_count, -100_000, dtype=np.int64), landmark_days)
    for days in post_days:
        windows[f"First{days}d"] = (
            np.zeros(row_count, dtype=np.int64),
            np.minimum(np.full(row_count, int(days), dtype=np.int64), landmark_days),
        )
    for days in pre_days:
        windows[f"Last{days}d"] = (landmark_days - int(days), landmark_days)

    columns: Dict[str, Any] = {}
    static_slice = static_table.iloc[patient_indices]
    for column_name in static_slice.columns:
        columns[column_name] = static_slice[column_name].to_numpy()

    patient_birth_years = birth_years[patient_indices]
    patient_tpx_years = transplant_years[patient_indices]
    has_birth_year = ~np.isnan(patient_birth_years)
    columns["Vital_Transplant age (days)_Current"] = np.where(has_birth_year, landmark_days.astype(np.float64), np.nan)
    columns["Vital_Patient age (years)_Current"] = np.where(
        has_birth_year, (patient_tpx_years - patient_birth_years) + (landmark_days / 365.25), np.nan
    )

    # Hospitalization overlap (strictly clamped at window_end <= landmark_days -> zero lookahead)
    hosp_start = hospital_start_days[patient_indices]
    hosp_stop = hospital_stop_days[patient_indices]
    has_hosp_start = ~np.isnan(hosp_start)
    if events_cfg.get("include_hospitalization", True):
        effective_start = np.where(has_hosp_start, hosp_start, 0.0)
        effective_stop = np.where(has_hosp_start, np.where(~np.isnan(hosp_stop), np.maximum(hosp_stop, hosp_start), hosp_start), 0.0)
        for window_name, (window_start, window_end) in windows.items():
            overlap_days = np.where(
                has_hosp_start,
                np.maximum(0.0, np.minimum(effective_stop, window_end) - np.maximum(effective_start, window_start)),
                0.0,
            ).astype(np.int64)
            columns[f"Hosp_days_{window_name}"] = overlap_days
            columns[f"Hosp_inpatient_{window_name}"] = (overlap_days > 0).astype(np.int8)

    # Numeric trajectories: labs, vitals, organ labs, patient indexes, virology, Banff
    rich_windows = set(numeric_cfg.get("rich_windows", ())) & set(windows)
    rich_stats = tuple(numeric_cfg.get("rich_stats", ()))
    default_stats = tuple(numeric_cfg.get("default_stats", ()))
    for prefix, group_key in (("Lab", "lab"), ("Vital", "vital"), ("OrganLab", "organ_lab")):
        for test_name, series_index in numeric_groups[group_key].items():
            for window_name, (window_start, window_end) in windows.items():
                stats = rich_stats if window_name in rich_windows else default_stats
                if not stats:
                    continue
                for stat_name, values in series_index.query(patient_indices, window_start, window_end, stats=stats).items():
                    if not drop_all_missing or not np.isnan(values).all():
                        columns[f"{prefix}_{test_name}_{window_name}_{stat_name}"] = values

    patient_index_stats = tuple(numeric_cfg.get("patient_index_stats", ()))
    if patient_index_stats:
        for test_name, series_index in numeric_groups["patient_index"].items():
            for window_name, (window_start, window_end) in windows.items():
                query_results = series_index.query(patient_indices, window_start, window_end, stats=patient_index_stats)
                for stat_name, values in query_results.items():
                    if not drop_all_missing or not np.isnan(values).all():
                        columns[f"Idx_{test_name}_{window_name}_{stat_name}"] = values

    virology_stat = numeric_cfg.get("virology_stat")
    if virology_stat:
        for virus_name, series_index in numeric_groups["virus"].items():
            for window_name, (window_start, window_end) in windows.items():
                log_summary = series_index.query(patient_indices, window_start, window_end, stats=(virology_stat,))[virology_stat]
                if not drop_all_missing or not np.isnan(log_summary).all():
                    columns[f"Vir_{virus_name}_{window_name}_{virology_stat}_log"] = log_summary

    banff_stat = numeric_cfg.get("banff_stat")
    if banff_stat:
        for banff_name, series_index in numeric_groups["banff"].items():
            for window_name, (window_start, window_end) in windows.items():
                banff_summary = series_index.query(patient_indices, window_start, window_end, stats=(banff_stat,))[banff_stat]
                if not drop_all_missing or not np.isnan(banff_summary).all():
                    columns[f"Banff_{banff_name}_{window_name}_{banff_stat}"] = banff_summary

    # Medication interval overlaps
    if events_cfg.get("include_medications", True):
        for prefix, group_key in (("Med", "med"), ("MedCat", "medcat")):
            for med_name, interval_index in interval_groups[group_key].items():
                for window_name, (window_start, window_end) in windows.items():
                    active = interval_index.active_in_window(patient_indices, window_start, window_end)
                    if not drop_all_missing or active.any():
                        columns[f"{prefix}_{med_name}_{window_name}"] = active

    # Binary clinical event indicators
    for prefix, group_key in (("Inf", "inf"), ("Rej", "rej"), ("OrgEv", "orgev"), ("Comorb", "comorb")):
        for category_name, keys in event_groups[group_key].items():
            for window_name, (window_start, window_end) in windows.items():
                occurred = has_event_in_window(keys, patient_indices, window_start + 1, window_end)
                if not drop_all_missing or occurred.any():
                    columns[f"{prefix}_{category_name}_{window_name}"] = occurred.astype(np.int8)

    # Rejection treatments (binary + counts)
    misc_events = event_groups["misc"]
    rej_treat_count_windows = set(events_cfg.get("rejection_treatment_count_windows", ()))
    for group_name, keys in event_groups["rej_treat"].items():
        for window_name, (window_start, window_end) in windows.items():
            event_counts = count_events_in_window(keys, patient_indices, window_start + 1, window_end)
            if not drop_all_missing or event_counts.any():
                columns[f"RejTreat_{group_name}_{window_name}"] = (event_counts > 0).astype(np.int8)
                if window_name in rej_treat_count_windows:
                    columns[f"RejTreat_{group_name}_{window_name}_count"] = event_counts

    if len(misc_events["rej_treat_all"]) > 0:
        for window_name, (window_start, window_end) in windows.items():
            event_counts = count_events_in_window(misc_events["rej_treat_all"], patient_indices, window_start + 1, window_end)
            if not drop_all_missing or event_counts.any():
                columns[f"RejTreat_Any_{window_name}"] = (event_counts > 0).astype(np.int8)
                columns[f"RejTreat_Any_{window_name}_count"] = event_counts

    # Substance use
    subuse_windows = [name for name in events_cfg.get("substance_use_windows", ()) if name in windows]
    for substance_name, keys in event_groups["subuse"].items():
        for window_name in subuse_windows:
            window_start, window_end = windows[window_name]
            occurred = has_event_in_window(keys, patient_indices, window_start + 1, window_end)
            if not drop_all_missing or occurred.any():
                columns[f"SubUse_{substance_name}_{window_name}"] = occurred.astype(np.int8)

    # Recurrent event counts
    count_windows = [name for name in events_cfg.get("count_windows", ()) if name in windows]
    if len(misc_events["inf_all"]) > 0:
        for window_name in count_windows:
            window_start, window_end = windows[window_name]
            event_counts = count_events_in_window(misc_events["inf_all"], patient_indices, window_start + 1, window_end)
            if not drop_all_missing or event_counts.any():
                columns[f"Inf_Any_{window_name}_count"] = event_counts

    for prefix, group_key in (("Inf", "inf_count"), ("Rej", "rej_count")):
        for category_name, keys in event_groups[group_key].items():
            for window_name in count_windows:
                window_start, window_end = windows[window_name]
                event_counts = count_events_in_window(keys, patient_indices, window_start + 1, window_end)
                if not drop_all_missing or event_counts.any():
                    columns[f"{prefix}_{category_name}_{window_name}_count"] = event_counts

    # Recency (days since most recent event / measurement / discharge)
    if recency_cfg.get("enabled", True):
        for recency_name, (group_name, key_name) in recency_cfg.get("events", {}).items():
            keys = event_groups.get(group_name, {}).get(key_name, np.empty(0, np.int64))
            elapsed = days_since_last_event(keys, patient_indices, landmark_days)
            if not drop_all_missing or not np.isnan(elapsed).all():
                columns[f"Recency_days_since_{recency_name}"] = elapsed

        for recency_name, (group_name, series_name) in recency_cfg.get("measurements", {}).items():
            series_index = numeric_groups.get(group_name, {}).get(series_name)
            if series_index is not None:
                elapsed = series_index.days_since_last(patient_indices, landmark_days)
                if not drop_all_missing or not np.isnan(elapsed).all():
                    columns[f"Recency_days_since_{recency_name}"] = elapsed

        if recency_cfg.get("include_hospital_discharge", True):
            was_discharged = has_hosp_start & (~np.isnan(hosp_stop)) & (hosp_stop <= landmark_days)
            if not drop_all_missing or was_discharged.any():
                columns["Recency_days_since_HospitalDischarge"] = np.where(was_discharged, landmark_days - hosp_stop, np.nan)

    # Immunology
    if events_cfg.get("include_immunology", True):
        dsa_stat = numeric_cfg.get("dsa_stat")
        dsa_index = numeric_groups["dsa"]["_dsa"]
        for window_name, (window_start, window_end) in windows.items():
            hla_positive = has_event_in_window(misc_events["hla_pos"], patient_indices, window_start + 1, window_end)
            if not drop_all_missing or hla_positive.any():
                columns[f"Immu_AntiHLA_{window_name}"] = hla_positive.astype(np.int8)
            if dsa_stat:
                dsa_summary = dsa_index.query(patient_indices, window_start, window_end, stats=(dsa_stat,))[dsa_stat]
                if not drop_all_missing or not np.isnan(dsa_summary).all():
                    dsa_col = f"Immu_MaxDSA_{window_name}_log" if dsa_stat == "max" else f"Immu_DSA_{window_name}_{dsa_stat}_log"
                    columns[dsa_col] = dsa_summary

        if len(misc_events["cm_any"]) > 0:
            history_floor = np.full(row_count, -100_000, dtype=np.int64)
            if not drop_all_missing or has_event_in_window(misc_events["cm_any"], patient_indices, history_floor, landmark_days).any():
                for crossmatch_name, positive_keys in event_groups["cm_pos"].items():
                    columns[f"Immu_{crossmatch_name}"] = has_event_in_window(
                        positive_keys, patient_indices, history_floor, landmark_days
                    ).astype(np.int8)

    return columns


class TabularFeatureEngine:
    """Pre-indexes all STCS tabular feature streams once from ``STCSStore``."""

    def __init__(
        self,
        store: STCSStore,
        train_patient_keys: Optional[set] = None,
        feature_config: Mapping[str, Any] = CLASSIC_ML_FEATURE_CONFIG,
    ):
        self.store = store
        self.feature_config = feature_config
        self._build_static_table()
        self._build_indexes(train_patient_keys=train_patient_keys)

    def _build_static_table(self) -> None:
        valid_serology_combos = {"D-/R-", "D-/R+", "D+/R-", "D+/R+"}
        feature_lists = self.feature_config["feature_lists"]
        allowed_static = set(feature_lists["static"])
        allowed_serology = set(feature_lists["serology"])
        static_groups = self.store.static_groups

        rows: List[Dict[str, Any]] = []
        for patient_index in range(self.store.patient_count):
            row: Dict[str, Any] = {}
            for prefix, group_dict in (
                ("Patient", static_groups["patient_demographics"][patient_index]),
                ("Donor", static_groups["donor_demographics"][patient_index]),
                ("Donor", static_groups["donor_medical"][patient_index]),
                ("Donor", static_groups["donor_social"][patient_index]),
                ("", static_groups["hla_mismatch"][patient_index]),
                ("", static_groups["transplant_info"][patient_index]),
                ("", static_groups["etiology"][patient_index]),
            ):
                for key, value in group_dict.items():
                    feature_name = f"{prefix} {key}" if prefix else key
                    if feature_name in allowed_static:
                        row[feature_name] = value
            for virus_name, value in static_groups["serology_mismatch"][patient_index].items():
                feature_name = f"Serology {virus_name}"
                if feature_name in allowed_serology:
                    row[feature_name] = value if value in valid_serology_combos else None
            rows.append(row)
        self.static_table = pd.DataFrame(rows)

    def rebuild_medication_indexes(self, train_patient_keys: Optional[set] = None) -> None:
        """Rebuild medication interval indexes using stop-day medians fit strictly on training patients."""
        feature_lists = self.feature_config["feature_lists"]
        allowed_medications = feature_lists["medications"]
        allowed_med_categories = feature_lists["medication_categories"]
        medications = (
            self.store.get_medications_for_train_keys(train_patient_keys)
            if train_patient_keys is not None
            else self.store.tables["medications"]
        )
        med_indexes: Dict[str, IntervalIndex] = {}
        med_category_indexes: Dict[str, IntervalIndex] = {}
        if not medications.empty:
            selected = medications[medications["name"].isin(allowed_medications)].copy()
            if not selected.empty:
                selected["role_name"] = selected["name"].map(MED_MAPPING).fillna(selected["name"])
                selected["stop_or_inf"] = (
                    selected["stop_day"].astype("float64").fillna(IntervalIndex.INF_STOP).to_numpy(dtype=np.int64)
                )
                for role_name, group in selected.groupby("role_name"):
                    med_indexes[str(role_name)] = IntervalIndex(
                        group["patient_idx"].to_numpy(np.int64),
                        group["start_day"].to_numpy(np.int64),
                        group["stop_or_inf"].to_numpy(np.int64),
                    )

            with_stop = medications.assign(
                stop_or_inf=medications["stop_day"].astype("float64").fillna(IntervalIndex.INF_STOP).to_numpy(dtype=np.int64)
            )
            for category_name, group in with_stop.groupby("drug_category"):
                if category_name in allowed_med_categories:
                    med_category_indexes[str(category_name)] = IntervalIndex(
                        group["patient_idx"].to_numpy(np.int64),
                        group["start_day"].to_numpy(np.int64),
                        group["stop_or_inf"].to_numpy(np.int64),
                    )
        self.interval_groups = {"med": med_indexes, "medcat": med_category_indexes}

    def _index_numeric_table(
        self, table_name: str, test_column: str, value_column: str, allowed_names: Optional[List[str]]
    ) -> Dict[str, NumericSeriesIndex]:
        indexed: Dict[str, NumericSeriesIndex] = {}
        table = self.store.tables[table_name]
        if table.empty:
            return indexed
        numeric_values = pd.to_numeric(table[value_column], errors="coerce")
        valid_mask = numeric_values.notna()
        if not valid_mask.any():
            return indexed
        for test_name, group in table.loc[valid_mask].assign(numeric_value=numeric_values.loc[valid_mask]).groupby(test_column):
            if allowed_names is None or test_name in allowed_names:
                indexed[str(test_name)] = NumericSeriesIndex(
                    group["patient_idx"].to_numpy(np.int64),
                    group["days_from_tpx"].to_numpy(np.int64),
                    group["numeric_value"].to_numpy(np.float64),
                )
        return indexed

    def _index_event_table(self, table_name: str, category_column: str, allowed_categories: List[str]) -> Dict[str, np.ndarray]:
        indexed: Dict[str, np.ndarray] = {}
        table = self.store.tables[table_name]
        if table.empty or category_column not in table.columns:
            return indexed
        for category_name, group in table.groupby(category_column):
            if category_name in allowed_categories:
                indexed[str(category_name)] = encode_sorted_keys(
                    group["patient_idx"].to_numpy(np.int64), group["days_from_tpx"].to_numpy(np.int64)
                )
        return indexed

    def _build_indexes(self, train_patient_keys: Optional[set] = None) -> None:
        feature_lists = self.feature_config["feature_lists"]
        events_cfg = self.feature_config["events"]

        virus_indexes: Dict[str, NumericSeriesIndex] = {}
        virology = self.store.tables["patient_virology"]
        if not virology.empty:
            log_loads = np.log10(pd.to_numeric(virology["result"], errors="coerce").fillna(0).clip(lower=0) + 1)
            for virus_name, group in virology.assign(log_load=log_loads).groupby("test"):
                if virus_name in feature_lists["viruses"]:
                    virus_indexes[str(virus_name)] = NumericSeriesIndex(
                        group["patient_idx"].to_numpy(np.int64),
                        group["days_from_tpx"].to_numpy(np.int64),
                        group["log_load"].to_numpy(np.float64),
                    )

        banff_indexes: Dict[str, NumericSeriesIndex] = {}
        rejections = self.store.tables["rejection_events"]
        if not rejections.empty:
            for column in BANFF_SCORE_COLUMNS:
                if column in rejections.columns and column in feature_lists["banff"]:
                    scores = pd.to_numeric(rejections[column], errors="coerce")
                    valid_scores = scores.notna()
                    if valid_scores.any():
                        banff_indexes[column] = NumericSeriesIndex(
                            rejections.loc[valid_scores, "patient_idx"].to_numpy(np.int64),
                            rejections.loc[valid_scores, "days_from_tpx"].to_numpy(np.int64),
                            scores.loc[valid_scores].to_numpy(np.float64),
                        )

        dsa_table = self.store.tables["immu_dsa"]
        if not dsa_table.empty:
            mfi_log = np.log10(pd.to_numeric(dsa_table["mfisubtracted"], errors="coerce").fillna(0).clip(lower=0) + 1)
            dsa_index = NumericSeriesIndex(
                dsa_table["patient_idx"].to_numpy(np.int64),
                dsa_table["days_from_tpx"].to_numpy(np.int64),
                mfi_log.to_numpy(np.float64),
            )
        else:
            dsa_index = NumericSeriesIndex(np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float64))

        self.numeric_groups: Dict[str, Dict[str, NumericSeriesIndex]] = {
            "lab": self._index_numeric_table("patient_labs", "test", "result", feature_lists["labs"]),
            "vital": self._index_numeric_table("vital_signs", "test", "result", feature_lists["vitals"]),
            "organ_lab": self._index_numeric_table("organ_labs", "test", "result", feature_lists["organ_labs"]),
            "patient_index": self._index_numeric_table("patient_indexes", "test", "result", feature_lists["patient_indexes"]),
            "virus": virus_indexes,
            "banff": banff_indexes,
            "dsa": {"_dsa": dsa_index},
        }

        inf_count_indexes: Dict[str, np.ndarray] = {}
        inf_all_keys = np.empty(0, dtype=np.int64)
        infections = self.store.tables["infection_events"]
        if not infections.empty:
            episodes = infections.drop_duplicates(subset=["patient_idx", "diseasekey"])
            inf_all_keys = _encode_event_keys_multiset(
                episodes["patient_idx"].to_numpy(np.int64), episodes["days_from_tpx"].to_numpy(np.int64)
            )
            for category in events_cfg.get("infection_count_categories", ("Bacteria", "Virus", "Fungi")):
                subset = episodes[episodes["category"] == category]
                inf_count_indexes[category] = _encode_event_keys_multiset(
                    subset["patient_idx"].to_numpy(np.int64), subset["days_from_tpx"].to_numpy(np.int64)
                )

        rej_count_indexes: Dict[str, np.ndarray] = {}
        if not rejections.empty and "rj" in rejections.columns:
            for category_name in feature_lists["rejections"]:
                subset = rejections[rejections["rj"] == category_name]
                rej_count_indexes[category_name] = _encode_event_keys_multiset(
                    subset["patient_idx"].to_numpy(np.int64), subset["days_from_tpx"].to_numpy(np.int64)
                )

        rej_treat_indexes: Dict[str, np.ndarray] = {}
        rej_treat_all_keys = np.empty(0, dtype=np.int64)
        rejection_treatments = self.store.tables.get("rejection_treatments")
        if rejection_treatments is not None and not rejection_treatments.empty:
            deduped = rejection_treatments.drop_duplicates(subset=["patient_idx", "biorejkey", "rjtreat_group"])
            rej_treat_all_keys = _encode_event_keys_multiset(
                deduped["patient_idx"].to_numpy(np.int64), deduped["days_from_tpx"].to_numpy(np.int64)
            )
            for group_name, group in deduped.groupby("rjtreat_group"):
                if group_name in feature_lists["rejection_treatments"]:
                    rej_treat_indexes[str(group_name)] = _encode_event_keys_multiset(
                        group["patient_idx"].to_numpy(np.int64), group["days_from_tpx"].to_numpy(np.int64)
                    )

        substance_yes_indexes: Dict[str, np.ndarray] = {}
        substance_use = self.store.tables.get("substance_use")
        if substance_use is not None and not substance_use.empty:
            for substance_name, group in substance_use[substance_use["result"] == "Yes"].groupby("test"):
                if substance_name in feature_lists["substance_use"]:
                    substance_yes_indexes[str(substance_name)] = encode_sorted_keys(
                        group["patient_idx"].to_numpy(np.int64), group["days_from_tpx"].to_numpy(np.int64)
                    )

        hla_table = self.store.tables["immu_hla"]
        positive_hla = hla_table[hla_table["immures"] == "Yes"] if (not hla_table.empty and "immures" in hla_table.columns) else pd.DataFrame()
        hla_positive_keys = (
            encode_sorted_keys(positive_hla["patient_idx"].to_numpy(np.int64), positive_hla["days_from_tpx"].to_numpy(np.int64))
            if not positive_hla.empty
            else np.empty(0, dtype=np.int64)
        )

        crossmatch_table = self.store.tables["immu_cm"]
        crossmatch_positive: Dict[str, np.ndarray] = {}
        crossmatch_any = (
            encode_sorted_keys(crossmatch_table["patient_idx"].to_numpy(np.int64), crossmatch_table["days_from_tpx"].to_numpy(np.int64))
            if not crossmatch_table.empty
            else np.empty(0, dtype=np.int64)
        )
        if not crossmatch_table.empty:
            for column in ("cm_t", "cm_b"):
                if column in crossmatch_table.columns:
                    positive_rows = crossmatch_table[
                        crossmatch_table[column].astype(str).str.lower().isin(["positive", "pos", "+", "1"])
                    ]
                    crossmatch_positive[column] = encode_sorted_keys(
                        positive_rows["patient_idx"].to_numpy(np.int64), positive_rows["days_from_tpx"].to_numpy(np.int64)
                    )

        self.event_groups: Dict[str, Dict[str, np.ndarray]] = {
            "inf": self._index_event_table("infection_events", "category", feature_lists["infections"]),
            "rej": self._index_event_table("rejection_events", "rj", feature_lists["rejections"]),
            "orgev": self._index_event_table("organ_events", "organevent", feature_lists["organ_events"]),
            "comorb": self._index_event_table("comorbidities", "category", feature_lists["comorbidities"]),
            "inf_count": inf_count_indexes,
            "rej_count": rej_count_indexes,
            "rej_treat": rej_treat_indexes,
            "subuse": substance_yes_indexes,
            "cm_pos": crossmatch_positive,
            "misc": {
                "inf_all": inf_all_keys,
                "rej_treat_all": rej_treat_all_keys,
                "hla_pos": hla_positive_keys,
                "cm_any": crossmatch_any,
            },
        }
        self.rebuild_medication_indexes(train_patient_keys=train_patient_keys)

    def extract_features(
        self,
        patient_indices: np.ndarray,
        landmark_days: np.ndarray,
        include_cumulative: Optional[bool] = None,
        post_transplant_days: Optional[List[int]] = None,
        pre_observation_days: Optional[List[int]] = None,
        feature_config: Optional[Mapping[str, Any]] = None,
    ) -> pd.DataFrame:
        feature_columns = extract_feature_columns(
            patient_indices=patient_indices,
            landmark_days=landmark_days,
            static_table=self.static_table,
            birth_years=self.store.birth_years,
            transplant_years=self.store.transplant_years,
            hospital_start_days=self.store.hospital_start_days,
            hospital_stop_days=self.store.hospital_stop_days,
            numeric_groups=self.numeric_groups,
            interval_groups=self.interval_groups,
            event_groups=self.event_groups,
            include_cumulative=include_cumulative,
            post_transplant_days=post_transplant_days,
            pre_observation_days=pre_observation_days,
            drop_all_missing=True,
            feature_config=feature_config if feature_config is not None else self.feature_config,
        )
        return pd.DataFrame(feature_columns)


def reorder_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Group columns cleanly: metadata, static, binary events, time series, then labels."""
    columns = dataframe.columns.tolist()
    meta_columns = [col for col in ("patientid", "patientkey", "time_step", "obs_end_days", "split_group") if col in columns]
    label_columns = sorted(col for col in columns if col.startswith("label_"))
    event_prefixes = (
        "Med_", "MedCat_", "Inf_", "Rej_", "RejTreat_", "Comorb_", "OrgEv_",
        "Immu_AntiHLA", "Immu_cm", "Immu_t", "Immu_b", "SubUse_",
    )
    time_series_prefixes = ("Lab_", "Vital_", "Idx_", "Vir_", "Banff_", "OrganLab_", "Immu_MaxDSA", "Immu_DSA", "Hosp_", "Recency_")
    assigned = set(meta_columns + label_columns)

    event_columns, time_series_columns, static_columns = [], [], []
    for column in columns:
        if column in assigned:
            continue
        if any(column.startswith(prefix) for prefix in event_prefixes):
            event_columns.append(column)
        elif any(column.startswith(prefix) for prefix in time_series_prefixes):
            time_series_columns.append(column)
        else:
            static_columns.append(column)
    return dataframe[meta_columns + sorted(static_columns) + sorted(event_columns) + sorted(time_series_columns) + label_columns]


def sanitize_and_reorder(
    dataframe: pd.DataFrame,
    reference_schema: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Dict[int, Any]]]:
    """Enforce integer dtypes on binary/count columns, encode categoricals, and order columns."""
    mappings: Dict[str, Dict[int, Any]] = {}
    if dataframe.empty:
        return dataframe, mappings
    if reference_schema is not None:
        dataframe = dataframe.reindex(columns=reference_schema["columns"])

    binary_columns = [col for col in dataframe.columns if is_binary_column(col)]
    if binary_columns:
        dataframe[binary_columns] = dataframe[binary_columns].fillna(0).astype("int8")
    count_columns = [col for col in dataframe.columns if col.endswith("_count")]
    if count_columns:
        dataframe[count_columns] = dataframe[count_columns].fillna(0).astype("int32")

    categorical_candidates = (
        [col for col in dataframe.columns if col in reference_schema["mappings"]]
        if reference_schema is not None
        else [
            col
            for col in dataframe.select_dtypes(include=["object", "string"]).columns
            if col not in {"patientkey", "patientid", "split_group"}
        ]
    )
    for column in categorical_candidates:
        if reference_schema is not None and column in reference_schema["mappings"]:
            ordered_labels = [label for _, label in sorted(reference_schema["mappings"][column].items())]
            dataframe[column] = pd.Categorical(dataframe[column], categories=ordered_labels, ordered=True).codes
            mappings[column] = reference_schema["mappings"][column]
        else:
            valid_count = int(dataframe[column].notna().sum())
            if valid_count == 0:
                dataframe = dataframe.drop(columns=[column])
                continue
            numeric_series = pd.to_numeric(dataframe[column], errors="coerce")
            if (numeric_series.notna().sum() / valid_count) > 0.5:
                dataframe[column] = numeric_series
            else:
                categorical = dataframe[column].astype("category")
                dataframe[column] = categorical.cat.codes
                mappings[column] = dict(enumerate(categorical.cat.categories))

    if reference_schema is not None:
        return dataframe[reference_schema["columns"]], mappings
    return reorder_columns(dataframe), mappings


def compute_master_schema(
    store: STCSStore,
    tabular_engine: TabularFeatureEngine,
    label_engine: LabelEngine,
    sorted_follow_ups: List[int],
    horizons: List[int] = HORIZON_LIST,
    post_transplant_days: Optional[List[int]] = None,
    pre_observation_days: Optional[List[int]] = None,
    include_cumulative: Optional[bool] = None,
    feature_config: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Discover canonical Classic ML column ordering and categorical mappings across anchor follow-ups."""
    active_config = feature_config if feature_config is not None else tabular_engine.feature_config
    windows_cfg = active_config["windows"]
    resolved_post_days = list(windows_cfg["post_transplant_days"]) if post_transplant_days is None else list(post_transplant_days)
    resolved_pre_days = list(windows_cfg["pre_observation_days"]) if pre_observation_days is None else list(pre_observation_days)
    resolved_cumulative = bool(windows_cfg["include_cumulative"]) if include_cumulative is None else bool(include_cumulative)

    follow_up_set = set(sorted_follow_ups)
    anchor_follow_ups = sorted(
        {sorted_follow_ups[0], sorted_follow_ups[len(sorted_follow_ups) // 2], sorted_follow_ups[-1]}
        | ({30, 90, 360} & follow_up_set)
    )
    discovered_columns = set()
    base_mappings: Dict[str, Dict[int, Any]] = {}

    for anchor_day in anchor_follow_ups:
        eligible_patients = np.flatnonzero(store.censor_days_teav > anchor_day)
        if len(eligible_patients) == 0:
            continue
        landmark_days = np.full(len(eligible_patients), int(anchor_day), dtype=np.int64)
        features = tabular_engine.extract_features(
            eligible_patients,
            landmark_days,
            include_cumulative=resolved_cumulative,
            post_transplant_days=resolved_post_days,
            pre_observation_days=resolved_pre_days,
            feature_config=active_config,
        )
        metadata = pd.DataFrame({
            "patientkey": store.cohort_table["patientkey"].iloc[eligible_patients].to_numpy(),
            "patientid": store.cohort_table["patid"].iloc[eligible_patients].to_numpy(),
            "obs_end_days": landmark_days,
            "split_group": np.full(len(eligible_patients), None, dtype=object),
        })
        labels = label_engine.compute_labels(eligible_patients, landmark_days, horizons, censor_mode="teav", prefixed=True)
        sanitized, anchor_mappings = sanitize_and_reorder(pd.concat([metadata, features, pd.DataFrame(labels)], axis=1))
        discovered_columns.update(sanitized.columns.tolist())
        for column, mapping in anchor_mappings.items():
            base_mappings.setdefault(column, mapping)

    ordered_columns = reorder_columns(pd.DataFrame(columns=sorted(discovered_columns))).columns.tolist()
    return {"columns": ordered_columns, "mappings": base_mappings}


def save_split_parquets(dataframe: pd.DataFrame, save_dir: str | Path) -> None:
    """Write separate ``train.parquet``, ``validation.parquet``, and ``test.parquet`` files."""
    if dataframe.empty:
        return
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "validation", "test"):
        subset = dataframe[dataframe["split_group"] == split_name].drop(columns=["split_group"])
        if not subset.empty:
            subset.to_parquet(save_dir / f"{split_name}.parquet", index=False)
