"""
Shared Binary & Survival Label Engine + Temporal Leakage Freeze.

Encodes (patient_index, day) events as sorted int64 composite keys
``patient_index * KEY_STRIDE + (day + DAY_OFFSET)`` so all 297 binary and
survival labels are computed in milliseconds via ``np.searchsorted`` across
``teav``, ``classic_ml``, and ``longitudinal`` with 100% shared logic.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.core.constants import GROUP_TO_CATEGORY, PATHOGEN_GROUPS, UNKNOWN_PATHOGENS

KEY_STRIDE = 1_000_000
DAY_OFFSET = 500_000
INF_DAY = np.int64(10**9)
NO_LIMIT_SENTINEL = np.int64(10**9)
INFECTION_CATEGORIES = ("Bacteria", "Virus", "Fungi")


def encode_sorted_keys(patient_indices: np.ndarray, event_days: np.ndarray) -> np.ndarray:
    """Encode (patient_index, event_day) pairs as sorted unique int64 composite keys."""
    if len(patient_indices) == 0:
        return np.empty(0, dtype=np.int64)
    composite_keys = (
        patient_indices.astype(np.int64) * KEY_STRIDE + (event_days.astype(np.int64) + DAY_OFFSET)
    )
    return np.unique(composite_keys)


def has_event_in_window(
    sorted_keys: np.ndarray,
    patient_indices: np.ndarray,
    window_start_days: np.ndarray,
    window_end_days: np.ndarray,
) -> np.ndarray:
    """Vectorized check for whether any event falls in [window_start_days, window_end_days] inclusive."""
    count = len(patient_indices)
    if len(sorted_keys) == 0 or count == 0:
        return np.zeros(count, dtype=bool)
    valid_window = window_start_days <= window_end_days
    lower_bound = patient_indices.astype(np.int64) * KEY_STRIDE + (window_start_days.astype(np.int64) + DAY_OFFSET)
    upper_bound = patient_indices.astype(np.int64) * KEY_STRIDE + (window_end_days.astype(np.int64) + DAY_OFFSET)
    positions = np.searchsorted(sorted_keys, lower_bound, side="left")
    in_bounds = positions < len(sorted_keys)
    safe_positions = np.where(in_bounds, positions, 0)
    return valid_window & in_bounds & (sorted_keys[safe_positions] <= upper_bound)


def first_event_after(
    sorted_keys: np.ndarray,
    patient_indices: np.ndarray,
    landmark_days: np.ndarray,
) -> np.ndarray:
    """Vectorized lookup of the earliest event day strictly after ``landmark_days`` (INF_DAY if none)."""
    count = len(patient_indices)
    if len(sorted_keys) == 0 or count == 0:
        return np.full(count, INF_DAY, dtype=np.int64)
    lower_bound = patient_indices.astype(np.int64) * KEY_STRIDE + (landmark_days.astype(np.int64) + 1 + DAY_OFFSET)
    upper_bound = patient_indices.astype(np.int64) * KEY_STRIDE + (KEY_STRIDE - 1)
    positions = np.searchsorted(sorted_keys, lower_bound, side="left")
    in_bounds = positions < len(sorted_keys)
    safe_positions = np.where(in_bounds, positions, 0)
    found = in_bounds & (sorted_keys[safe_positions] <= upper_bound)
    return np.where(found, (sorted_keys[safe_positions] % KEY_STRIDE) - DAY_OFFSET, INF_DAY)


def format_label_column(raw_name: str, prefixed: bool = True) -> str:
    """Normalize a label display name to canonical ``label_*`` column naming."""
    return f"label_{raw_name.lower().replace(' ', '_')}" if prefixed else raw_name


def compute_landmark_labels(
    *,
    patient_indices: np.ndarray,
    landmark_days: np.ndarray,
    censor_days: np.ndarray,
    death_days: np.ndarray,
    graft_loss_days: np.ndarray,
    event_keys: Mapping[str, np.ndarray],
    horizons: Sequence[int],
    pathogen_groups: Sequence[str] = tuple(PATHOGEN_GROUPS.keys()),
    group_to_category: Mapping[str, str] = GROUP_TO_CATEGORY,
    label_keys: Optional[Sequence[str]] = None,
    prefixed: bool = True,
    days_to_limit: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Single canonical vectorized label engine shared by ``teav``, ``classic_ml``,
    and ``longitudinal``.

    ``event_keys`` expects sorted composite-key arrays under:
      - ``sig_inf_all``, ``gl_event_keys``, ``death_event_keys``
      - ``sig_inf_cat__{category}``, ``sig_inf_unk__{category}``
      - ``sig_inf_grp_bin__{group_id}``, ``sig_inf_grp_surv__{group_id}``

    When ``days_to_limit`` is provided (temporal split train/validation), any
    binary horizon or survival endpoint crossing the temporal wall is strictly
    masked/right-censored at the wall.
    """
    patient_indices = np.asarray(patient_indices, dtype=np.int64)
    landmark_days = np.asarray(landmark_days, dtype=np.int64)
    wanted_labels = set(label_keys) if label_keys is not None else None

    patient_censor = censor_days[patient_indices]
    patient_death = death_days[patient_indices]
    patient_graft_loss = graft_loss_days[patient_indices]
    censor_with_death = np.minimum(patient_censor, patient_death)

    requested_horizons = [
        int(horizon)
        for horizon in horizons
        if wanted_labels is None or any(key.endswith(f"_{int(horizon):04d}d") for key in wanted_labels)
    ]

    output: Dict[str, np.ndarray] = {}

    for horizon in requested_horizons:
        window_start = landmark_days + 1
        window_end = landmark_days + horizon
        is_censored = patient_censor < window_end
        effective_end = np.minimum(window_end, patient_censor)

        def _resolve_binary(has_event: np.ndarray) -> np.ndarray:
            return np.where(has_event, 1, np.where(is_censored, -100, 0)).astype(np.int64)

        for display_name, key_name in (
            (f"Infection {horizon:04d}D", "sig_inf_all"),
            (f"Graft loss {horizon:04d}D", "gl_event_keys"),
            (f"Death {horizon:04d}D", "death_event_keys"),
        ):
            column_name = format_label_column(display_name, prefixed=prefixed)
            if wanted_labels is None or column_name in wanted_labels:
                has_event = has_event_in_window(event_keys[key_name], patient_indices, window_start, effective_end)
                output[column_name] = _resolve_binary(has_event)

        for category in INFECTION_CATEGORIES:
            column_name = format_label_column(f"Infection {category} {horizon:04d}D", prefixed=prefixed)
            if wanted_labels is None or column_name in wanted_labels:
                has_event = has_event_in_window(
                    event_keys[f"sig_inf_cat__{category}"], patient_indices, window_start, effective_end
                )
                output[column_name] = _resolve_binary(has_event)

        needed_groups = [
            group_id
            for group_id in pathogen_groups
            if wanted_labels is None or format_label_column(f"Infection grp {group_id} {horizon:04d}D", prefixed=prefixed) in wanted_labels
        ]
        if needed_groups:
            has_unknown_by_category = {
                category: has_event_in_window(
                    event_keys[f"sig_inf_unk__{category}"], patient_indices, window_start, effective_end
                )
                for category in INFECTION_CATEGORIES
            }
            for group_id in needed_groups:
                column_name = format_label_column(f"Infection grp {group_id} {horizon:04d}D", prefixed=prefixed)
                has_member = has_event_in_window(
                    event_keys[f"sig_inf_grp_bin__{group_id}"], patient_indices, window_start, effective_end
                )
                unknown_in_category = has_unknown_by_category[group_to_category[group_id]]
                output[column_name] = np.where(
                    has_member, 1, np.where(is_censored | unknown_in_category, -100, 0)
                ).astype(np.int64)

    want_survival = wanted_labels is None or any(key.endswith(("_time", "_status")) for key in wanted_labels)
    if want_survival:
        def _add_survival_endpoint(outcome_key: str, target_days_fn, effective_censor: np.ndarray) -> None:
            display_prefix = outcome_key.replace("_", " ").capitalize()
            time_column = format_label_column(f"{display_prefix} time", prefixed=prefixed)
            status_column = format_label_column(f"{display_prefix} status", prefixed=prefixed)
            if wanted_labels is not None and time_column not in wanted_labels and status_column not in wanted_labels:
                return
            target_days = target_days_fn()
            has_event = (target_days < INF_DAY) & (target_days <= effective_censor)
            end_days = np.where(has_event, target_days, effective_censor)
            output[time_column] = np.maximum(0, end_days - landmark_days).astype(np.int64)
            output[status_column] = has_event.astype(np.int64)

        _add_survival_endpoint("death", lambda: patient_death, patient_censor)
        _add_survival_endpoint("graft_loss", lambda: patient_graft_loss, censor_with_death)
        _add_survival_endpoint(
            "infection",
            lambda: first_event_after(event_keys["sig_inf_all"], patient_indices, landmark_days),
            censor_with_death,
        )
        for group_id in pathogen_groups:
            _add_survival_endpoint(
                f"grp_{group_id}",
                lambda gid=group_id: first_event_after(event_keys[f"sig_inf_grp_surv__{gid}"], patient_indices, landmark_days),
                censor_with_death,
            )
        for category in INFECTION_CATEGORIES:
            _add_survival_endpoint(
                f"infection_{category.lower()}",
                lambda cat=category: first_event_after(event_keys[f"sig_inf_cat__{cat}"], patient_indices, landmark_days),
                censor_with_death,
            )

    if days_to_limit is not None:
        patient_limit_days = days_to_limit[patient_indices]
        wall_durations = np.maximum(0, patient_limit_days - landmark_days).astype(np.int64)
        for horizon in requested_horizons:
            crosses_wall = (landmark_days + horizon) > patient_limit_days
            if crosses_wall.any():
                suffix = f"_{horizon:04d}d"
                for column_name in output:
                    if column_name.endswith(suffix):
                        output[column_name] = np.where(crosses_wall, -100, output[column_name])
        for time_column in [column_name for column_name in output if column_name.endswith("_time")]:
            crosses_wall = (landmark_days + output[time_column]) > patient_limit_days
            if crosses_wall.any():
                output[time_column] = np.where(crosses_wall, wall_durations, output[time_column])
                status_column = time_column[:-5] + "_status"
                if status_column in output:
                    output[status_column] = np.where(crosses_wall, 0, output[status_column])

    return output


class LabelEngine:
    """Pre-indexes all outcome event streams once from ``STCSStore``."""

    def __init__(self, store) -> None:
        self.store = store
        infections = store.tables["infection_events"]
        if not infections.empty:
            significant = infections[infections["clinically_significant"].fillna(False).astype(bool)]
        else:
            significant = pd.DataFrame(columns=["patient_idx", "days_from_tpx", "category", "pathogen_species"])

        self.event_keys: Dict[str, np.ndarray] = {
            "sig_inf_all": encode_sorted_keys(
                significant["patient_idx"].to_numpy(dtype=np.int64),
                significant["days_from_tpx"].to_numpy(dtype=np.int64),
            ),
        }

        for category in INFECTION_CATEGORIES:
            category_rows = significant[significant["category"] == category]
            self.event_keys[f"sig_inf_cat__{category}"] = encode_sorted_keys(
                category_rows["patient_idx"].to_numpy(dtype=np.int64),
                category_rows["days_from_tpx"].to_numpy(dtype=np.int64),
            )
            unknown_rows = category_rows[category_rows["pathogen_species"].isin(UNKNOWN_PATHOGENS.get(category, []))]
            self.event_keys[f"sig_inf_unk__{category}"] = encode_sorted_keys(
                unknown_rows["patient_idx"].to_numpy(dtype=np.int64),
                unknown_rows["days_from_tpx"].to_numpy(dtype=np.int64),
            )

        for group_id, members in PATHOGEN_GROUPS.items():
            category = GROUP_TO_CATEGORY[group_id]
            binary_rows = significant[
                (significant["category"] == category) & (significant["pathogen_species"].isin(members))
            ]
            self.event_keys[f"sig_inf_grp_bin__{group_id}"] = encode_sorted_keys(
                binary_rows["patient_idx"].to_numpy(dtype=np.int64),
                binary_rows["days_from_tpx"].to_numpy(dtype=np.int64),
            )
            survival_rows = significant[significant["pathogen_species"].isin(members)]
            self.event_keys[f"sig_inf_grp_surv__{group_id}"] = encode_sorted_keys(
                survival_rows["patient_idx"].to_numpy(dtype=np.int64),
                survival_rows["days_from_tpx"].to_numpy(dtype=np.int64),
            )

        graft_losses = store.tables["graft_loss_events"]
        self.event_keys["gl_event_keys"] = (
            encode_sorted_keys(
                graft_losses["patient_idx"].to_numpy(dtype=np.int64),
                graft_losses["days_from_tpx"].to_numpy(dtype=np.int64),
            )
            if not graft_losses.empty
            else np.empty(0, dtype=np.int64)
        )

        deaths = store.tables["death_events"]
        self.event_keys["death_event_keys"] = (
            encode_sorted_keys(
                deaths["patient_idx"].to_numpy(dtype=np.int64),
                deaths["days_from_tpx"].to_numpy(dtype=np.int64),
            )
            if not deaths.empty
            else np.empty(0, dtype=np.int64)
        )

    def compute_labels(
        self,
        patient_indices: np.ndarray,
        landmark_days: np.ndarray,
        horizons: Sequence[int],
        censor_mode: str = "teav",
        prefixed: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Compute all binary and survival labels for ``(patient_indices, landmark_days)``."""
        censor_days = (
            self.store.censor_days_longitudinal if censor_mode == "longitudinal" else self.store.censor_days_teav
        )
        return compute_landmark_labels(
            patient_indices=patient_indices,
            landmark_days=landmark_days,
            censor_days=censor_days,
            death_days=self.store.death_days,
            graft_loss_days=self.store.graft_loss_days,
            event_keys=self.event_keys,
            horizons=horizons,
            prefixed=prefixed,
        )


def apply_temporal_mask_tabular(
    dataframe: pd.DataFrame,
    transplant_date_map: Dict[str, pd.Timestamp],
    limit_date: Optional[pd.Timestamp],
    horizons: Sequence[int],
) -> pd.DataFrame:
    """Enforce the temporal wall on train/validation rows of a tabular panel DataFrame."""
    if limit_date is None or dataframe.empty or "obs_end_days" not in dataframe.columns:
        return dataframe

    masked = dataframe.copy()
    is_train_or_val = masked["split_group"].isin(["train", "validation"]).to_numpy()
    transplant_dates = pd.to_datetime(masked["patientkey"].map(transplant_date_map))
    limit_timestamp = pd.to_datetime(limit_date)

    observation_dates = transplant_dates + pd.to_timedelta(masked["obs_end_days"], unit="D")
    exceeds_wall = is_train_or_val & (observation_dates > limit_timestamp).to_numpy()
    if exceeds_wall.any():
        masked = masked.loc[~exceeds_wall].reset_index(drop=True)
        is_train_or_val = masked["split_group"].isin(["train", "validation"]).to_numpy()
        transplant_dates = pd.to_datetime(masked["patientkey"].map(transplant_date_map))

    for horizon in horizons:
        horizon_columns = [
            column
            for column in masked.columns
            if column.startswith("label_") and (f"_{horizon:04d}d" in column or f"_{horizon}d" in column)
        ]
        if not horizon_columns:
            continue
        prediction_end = transplant_dates + pd.to_timedelta(masked["obs_end_days"] + horizon, unit="D")
        leaks_future = is_train_or_val & (prediction_end > limit_timestamp).to_numpy()
        if leaks_future.any():
            masked.loc[leaks_future, horizon_columns] = -100

    wall_durations = (
        ((limit_timestamp - transplant_dates).dt.days - masked["obs_end_days"])
        .clip(lower=0)
        .fillna(0)
        .astype(np.int64)
    )
    for time_column in [col for col in masked.columns if col.startswith("label_") and col.endswith("_time")]:
        status_column = time_column[:-5] + "_status"
        durations = pd.to_numeric(masked[time_column], errors="coerce")
        survival_end = transplant_dates + pd.to_timedelta(masked["obs_end_days"] + durations.fillna(0.0), unit="D")
        leaks_future = is_train_or_val & (durations >= 0).to_numpy() & (survival_end > limit_timestamp).to_numpy()
        if leaks_future.any():
            masked.loc[leaks_future, time_column] = wall_durations.loc[leaks_future]
            if status_column in masked.columns:
                masked.loc[leaks_future, status_column] = 0

    return masked


def sample_landmarks(
    splits: np.ndarray,
    max_allowed_follow_up: np.ndarray,
    split: str,
    mode: str = "fixed_grid",
    fixed_follow_ups: Sequence[int] = (),
    stride_days: int = 30,
    max_follow_up_cap: int = 3600,
    seed: int = 1234,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample leak-free ``(patient_indices, landmark_days)`` for ``fixed_grid`` or ``random_landmark``."""
    split_patients = np.flatnonzero(splits == split)
    if len(split_patients) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    if mode == "fixed_grid":
        patient_chunks, landmark_chunks = [], []
        max_allowed = max_allowed_follow_up[split_patients]
        for follow_up_day in fixed_follow_ups:
            eligible = max_allowed >= int(follow_up_day)
            if eligible.any():
                chosen = split_patients[eligible]
                patient_chunks.append(chosen)
                landmark_chunks.append(np.full(len(chosen), int(follow_up_day), dtype=np.int64))
        if not patient_chunks:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        return np.concatenate(patient_chunks), np.concatenate(landmark_chunks)

    if mode == "random_landmark":
        generator = np.random.default_rng(seed)
        max_days = np.minimum(max_allowed_follow_up[split_patients], int(max_follow_up_cap))
        valid_mask = max_days >= 0
        valid_patients, valid_max_days = split_patients[valid_mask], max_days[valid_mask]
        if len(valid_patients) == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        samples_per_patient = 1 + (valid_max_days // max(1, int(stride_days)))
        patient_indices = np.repeat(valid_patients, samples_per_patient)
        landmark_days = generator.integers(0, np.repeat(valid_max_days, samples_per_patient) + 1, dtype=np.int64)
        return patient_indices, landmark_days

    raise ValueError(f"Unsupported mode='{mode}' (expected 'fixed_grid' or 'random_landmark').")
