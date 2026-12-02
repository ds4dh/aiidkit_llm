"""
t-EAV Dataset Builder, Portable Store & PyTorch Dataset (``v4.0/teav``).

Extracts every cohort patient's static, chronologically sorted timed, and
active-medication streams once from ``STCSStore``, fits token vocabulary and
empirical quantile bins strictly on training patients, and saves one compact
portable store per split (~5.4 MB/split):
  - ``manifest.json``  — train-only vocabulary, quantile bounds, horizons, eval landmarks
  - ``cohort.parquet`` — per-patient metadata, censor/event days, temporal cutoffs
  - ``sequences.npz``  — pre-tokenized CSR static, timed, and active-medication arrays
  - ``labels.npz``     — pre-sorted outcome event keys for O(log K) label lookup

``TEAVDataset`` serves ``mode='pretraining'``, ``mode='fixed_grid'`` (val/test),
and ``mode='random_landmark'`` (continuous daily landmarks with per-epoch
resampling and global-salience middle truncation).
"""

from __future__ import annotations

import json
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from torch.utils.data import Dataset as TorchDataset

from src.core.constants import (
    BANFF_SCORE_COLUMNS,
    FOLLOW_UP_LIST,
    GLOBAL_SALIENT_ENTITIES,
    GROUP_TO_CATEGORY,
    HORIZON_LIST,
    INFECTION_REGISTRY,
    MIN_TEST_SAMPLES,
    PATHOGEN_GROUPS,
)
from src.core.labels import NO_LIMIT_SENTINEL, LabelEngine, compute_landmark_labels, sample_landmarks
from src.core.store import STCSStore

QUANTILE_BIN_LABELS = ["Lowest", "Lower", "Low", "Middle", "High", "Higher", "Highest"]
FORMAT_VERSION = "stcs_dynamic_teav_v1"
OPEN_MEDICATION_STOP_DAY = 10**9


def _entity_sort_rank(entity: str) -> int:
    if entity.startswith("LABEL"):
        return 0
    if entity.startswith("Patient"):
        return 1
    if entity.startswith("Donor"):
        return 2
    return 3


def _normalize_numeric_value(
    numeric_value: float,
    bin_lefts: np.ndarray,
    bin_rights: np.ndarray,
    num_bins: int,
    median_width: float,
    is_right_skewed: bool,
    is_left_skewed: bool,
) -> Tuple[int, float]:
    """Map a numeric measurement to ``(quantile_bin_index, continuous_cdf_in_minus1_plus1)``."""
    if not np.isfinite(numeric_value):
        return 0, float("nan")
    if numeric_value <= bin_lefts[0]:
        return 0, -1.0
    if numeric_value >= bin_rights[-1]:
        return num_bins - 1, 1.0

    bin_index = int(np.clip(np.searchsorted(bin_rights, numeric_value, side="left"), 0, num_bins - 1))
    bin_width = float(bin_rights[bin_index] - bin_lefts[bin_index])
    if bin_width > 1e-12:
        linear_fraction = float(np.clip((numeric_value - float(bin_lefts[bin_index])) / bin_width, 0.0, 1.0))
        width_ratio = bin_width / median_width if median_width > 1e-12 else 1.0
        if is_right_skewed and bin_index >= (num_bins // 2) and width_ratio > 1.5:
            within_bin_fraction = float(np.log1p((width_ratio - 1.0) * linear_fraction) / np.log(width_ratio))
        elif is_left_skewed and bin_index <= (num_bins // 2) and width_ratio > 1.5:
            within_bin_fraction = float(1.0 - np.log1p((width_ratio - 1.0) * (1.0 - linear_fraction)) / np.log(width_ratio))
        else:
            within_bin_fraction = linear_fraction
    else:
        within_bin_fraction = 0.5
    normalized_value = float(2.0 * ((bin_index + within_bin_fraction) / float(num_bins)) - 1.0)
    return bin_index, normalized_value


def _tokenize_value(
    attribute: str,
    raw_value: str,
    vocab: Dict[str, int],
    bin_bounds: Dict[str, Tuple[np.ndarray, np.ndarray, int, float, bool, bool]],
    unknown_token_id: int,
) -> Tuple[int, float]:
    """Tokenize one attribute value into ``(token_id, continuous_normalized_value)``."""
    token_text = str(raw_value)
    normalized_value = float("nan")
    if attribute in bin_bounds:
        try:
            bin_index, normalized_value = _normalize_numeric_value(float(raw_value), *bin_bounds[attribute])
            if np.isfinite(normalized_value):
                token_text = QUANTILE_BIN_LABELS[min(bin_index, len(QUANTILE_BIN_LABELS) - 1)]
        except (ValueError, TypeError):
            pass
    else:
        try:
            token_text = str(int(float(raw_value)))
        except (ValueError, TypeError):
            pass
    return int(vocab.get(token_text, unknown_token_id)), float(normalized_value)


def _extract_patient_streams(
    store: STCSStore,
    train_patient_keys: Optional[set] = None,
) -> Tuple[
    List[Tuple[List[str], List[str], List[str]]],
    List[Tuple[List[int], List[str], List[str], List[str], List[int], List[int]]],
    List[List[Tuple[int, int, str, str]]],
    int,
    int,
]:
    """Extract per-patient static, chronologically sorted timed, and active-medication streams."""
    patient_count = store.patient_count
    static_buckets: List[List[Tuple[int, str, int, str, str]]] = [[] for _ in range(patient_count)]
    timed_buckets: List[List[Tuple[int, int, str, int, str, str]]] = [[] for _ in range(patient_count)]
    stream_order = 0

    def _next_stream_order() -> int:
        nonlocal stream_order
        stream_order += 1
        return stream_order * 1_000_000

    # 1. Static baseline groups
    for group_name, entity_name in (
        ("transplant_info", "Transplant info"),
        ("patient_demographics", "Patient info"),
        ("donor_demographics", "Donor info"),
        ("donor_medical", "Donor info"),
        ("donor_social", "Donor info"),
        ("etiology", "Patient info"),
        ("hla_mismatch", "Mismatch info"),
        ("serology_mismatch", "Serology info"),
    ):
        rank = _entity_sort_rank(entity_name)
        order_base = _next_stream_order()
        for patient_index, fields in enumerate(store.static_groups[group_name]):
            bucket = static_buckets[patient_index]
            for offset, (attribute, value) in enumerate(fields.items()):
                if pd.notna(value):
                    bucket.append((rank, entity_name, order_base + offset, str(attribute), str(value)))

    def _append_timed(
        table: Optional[pd.DataFrame],
        entity_name: str,
        time_column: str = "days_from_tpx",
        attribute_column: Optional[str] = None,
        constant_attribute: Optional[str] = None,
        value_column: Optional[str] = None,
        deduplicate: bool = False,
    ) -> None:
        if table is None or table.empty or (value_column is not None and value_column not in table.columns):
            return
        order_base = _next_stream_order()
        rank = _entity_sort_rank(entity_name)
        valid_mask = table[time_column].notna().to_numpy() & table[value_column].notna().to_numpy()
        if not valid_mask.any():
            return

        patient_array = table["patient_idx"].to_numpy()[valid_mask]
        day_array = table[time_column].to_numpy()[valid_mask].astype(np.int64)
        value_array = table[value_column].to_numpy()[valid_mask]
        attribute_array = (
            None if constant_attribute is not None else [str(item) for item in table[attribute_column].to_numpy()[valid_mask]]
        )

        seen_keys = set() if deduplicate else None
        for row_index in range(len(patient_array)):
            patient_index = int(patient_array[row_index])
            event_day = int(day_array[row_index])
            attribute = constant_attribute if constant_attribute is not None else attribute_array[row_index]
            value_text = str(value_array[row_index])
            if seen_keys is not None:
                dedup_key = (patient_index, event_day, attribute, value_text)
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
            timed_buckets[patient_index].append((event_day, rank, entity_name, order_base + row_index, attribute, value_text))

    # 2. Labs & indexes
    _append_timed(store.tables["patient_labs"], "Patient lab", attribute_column="test", value_column="result")
    _append_timed(store.tables["organ_labs"], "Organ lab", attribute_column="test", value_column="result")
    _append_timed(store.tables["patient_indexes"], "Patient lab", attribute_column="test", value_column="result")

    # 3. Medications (train-split-only stop-day imputation + active-med intervals)
    medications = (
        store.get_medications_for_train_keys(train_patient_keys)
        if train_patient_keys is not None
        else store.tables["medications"]
    )
    medication_intervals: List[List[Tuple[int, int, str, str]]] = [[] for _ in range(patient_count)]
    if not medications.empty:
        for category in sorted(medications["drug_category"].dropna().unique()):
            category_rows = medications[medications["drug_category"] == category]
            _append_timed(category_rows, "Medication", time_column="start_day", constant_attribute=f"Start ({category})", value_column="name")
            _append_timed(category_rows.dropna(subset=["stop_day"]), "Medication", time_column="stop_day", constant_attribute=f"Stop ({category})", value_column="name")
        for patient_index, start_day, stop_day, category, drug_name in zip(
            medications["patient_idx"], medications["start_day"], medications["stop_day"], medications["drug_category"], medications["name"]
        ):
            if pd.notna(start_day) and pd.notna(drug_name):
                effective_stop = int(stop_day) if pd.notna(stop_day) else OPEN_MEDICATION_STOP_DAY
                medication_intervals[int(patient_index)].append((int(start_day), effective_stop, str(category), str(drug_name)))

    # 4. Vitals & reserved ordering slots for landmark-injected ages and active medications
    _append_timed(store.tables["vital_signs"], "Patient vitals", attribute_column="test", value_column="result")
    derived_age_order = _next_stream_order()
    _next_stream_order()  # reserved hospitalization slot
    active_med_order = _next_stream_order()

    # 5. Substance use, serology, virology
    _append_timed(store.tables["substance_use"], "Social History", attribute_column="test", value_column="result")
    _append_timed(store.tables["patient_serology"], "Patient serology", attribute_column="test", value_column="result")

    virology = store.tables["patient_virology"]
    if not virology.empty:
        deduped_virology = virology.drop_duplicates(subset=["patient_idx", "days_from_tpx", "test"]).copy()
        deduped_virology["virus_name"] = deduped_virology["test"].astype(str).str.split().str[0].str.upper()
        deduped_virology["log_viral_load"] = np.log10(
            pd.to_numeric(deduped_virology["result"], errors="coerce").fillna(0).clip(lower=0) + 1
        ).round(4)
        _append_timed(deduped_virology, "Virology", constant_attribute="Detection", value_column="virus_name")
        _append_timed(deduped_virology, "Virology", constant_attribute="Viral load (log[copies/ml])", value_column="log_viral_load")
        if "bkv_dynamic" in deduped_virology.columns:
            _append_timed(deduped_virology, "Virology", constant_attribute="Dynamics", value_column="bkv_dynamic")

    # 6. Immunology
    hla_table = store.tables["immu_hla"]
    if not hla_table.empty:
        hla_formatted = hla_table.assign(
            attribute_label="Anti-HLA (" + hla_table["hlariskgroup"].fillna("Unknown").astype(str) + ")"
        )
        _append_timed(hla_formatted, "Immunology", attribute_column="attribute_label", value_column="immures")

    crossmatch_table = store.tables["immu_cm"]
    if not crossmatch_table.empty:
        method_label = crossmatch_table["immu_method"].fillna("Unknown").astype(str)
        cm_formatted = crossmatch_table.assign(
            attribute_t="Crossmatch T (" + method_label + ")",
            attribute_b="Crossmatch B (" + method_label + ")",
        )
        _append_timed(cm_formatted, "Immunology", attribute_column="attribute_t", value_column="cm_t")
        _append_timed(cm_formatted, "Immunology", attribute_column="attribute_b", value_column="cm_b")

    dsa_table = store.tables["immu_dsa"]
    if not dsa_table.empty:
        mfi_numeric = pd.to_numeric(dsa_table["mfisubtracted"], errors="coerce").fillna(0).clip(lower=0)
        dsa_formatted = dsa_table.assign(
            attribute_label="DSA Class " + dsa_table["dsaclass"].fillna("?").astype(str),
            mfi_log=np.log10(mfi_numeric + 1).round(4),
        )
        _append_timed(dsa_formatted, "Immunology", attribute_column="attribute_label", value_column="mfi_log")

    # 7. Transplant, organ, dialysis, biopsy/rejection, rejection treatments, malignancy, comorbidities
    _append_timed(store.tables["transplant_events"], "Transplant info", attribute_column="type", value_column="organ_type")
    _append_timed(store.tables["organ_events"], "Organ event", constant_attribute="Diagnosis", value_column="organevent")
    _append_timed(store.tables["dialysis_events"], "Patient treatment", constant_attribute="Dialysis session", value_column="dialysis_posttx")

    rejections = store.tables["rejection_events"]
    if not rejections.empty:
        if "rj" in rejections.columns:
            _append_timed(rejections, "Biopsy", constant_attribute="Rejection diagnosis", value_column="rj")
        for score_column in BANFF_SCORE_COLUMNS:
            if score_column in rejections.columns:
                _append_timed(rejections, "Biopsy", constant_attribute=f"Banff - {score_column}", value_column=score_column)
        for column, label in (("biops", "Type"), ("adequacy", "Adequacy"), ("clinical", "Presentation")):
            if column in rejections.columns:
                _append_timed(rejections, "Biopsy", constant_attribute=label, value_column=column)

    _append_timed(store.tables.get("rejection_treatments"), "Rejection treatment", constant_attribute="Treatment", value_column="rjtreat", deduplicate=True)

    cancers = store.tables["cancer_events"]
    if not cancers.empty:
        for column, label in (("cancer_status", "Status"), ("cancer_staging", "Staging")):
            if column in cancers.columns:
                _append_timed(cancers, "Malignancy", constant_attribute=label, value_column=column)

    comorbidities = store.tables["comorbidities"]
    if not comorbidities.empty:
        for is_pre_transplant, group in comorbidities.groupby("is_pre", dropna=False):
            entity_name = "History" if is_pre_transplant else "Comorbidity"
            _append_timed(group, entity_name, constant_attribute="Category", value_column="category", deduplicate=True)
            _append_timed(group, entity_name, constant_attribute="Diagnosis", value_column="patdiagnosis", deduplicate=True)

    # 8. Infection events
    infections = store.tables["infection_events"]
    if not infections.empty:
        infection_order = _next_stream_order()
        infection_rank = _entity_sort_rank("Infection")
        core_attributes = {key: INFECTION_REGISTRY["attribute"][key] for key in ("category", "inftype", "clinically_significant")}
        resistance_attributes = INFECTION_REGISTRY["resistance"]

        first_per_episode = infections.drop_duplicates(subset=["patient_idx", "diseasekey"], keep="first")
        row_counter = 0
        for column, label in core_attributes.items():
            if column not in first_per_episode.columns:
                continue
            for patient_index, day, value in zip(first_per_episode["patient_idx"], first_per_episode["days_from_tpx"], first_per_episode[column]):
                if pd.notna(value):
                    row_counter += 1
                    timed_buckets[int(patient_index)].append((int(day), infection_rank, "Infection", infection_order + row_counter, label, str(value)))

        for column, label in (("infsite", "Site"), ("pathogen_species", "Pathogen")):
            if column not in infections.columns:
                continue
            subset = infections[["patient_idx", "diseasekey", "days_from_tpx", column]].dropna(subset=[column]).drop_duplicates()
            for patient_index, day, value in zip(subset["patient_idx"], subset["days_from_tpx"], subset[column]):
                row_counter += 1
                timed_buckets[int(patient_index)].append((int(day), infection_rank, "Infection", infection_order + row_counter, label, str(value)))

        for resistance_col, resistance_label in resistance_attributes.items():
            if resistance_col not in infections.columns:
                continue
            subset = infections[infections[resistance_col].isin(["Yes", "No"])][
                ["patient_idx", "diseasekey", "days_from_tpx", resistance_col]
            ].drop_duplicates()
            for patient_index, day, value in zip(subset["patient_idx"], subset["days_from_tpx"], subset[resistance_col]):
                row_counter += 1
                timed_buckets[int(patient_index)].append((int(day), infection_rank, "Infection", infection_order + row_counter, resistance_label, str(value)))

    # 9. Graft loss & Death
    graft_losses = store.tables["graft_loss_events"]
    if not graft_losses.empty:
        if "pnfpgd_ind" in graft_losses.columns:
            _append_timed(
                graft_losses[["patient_idx", "days_from_tpx", "pnfpgd_ind"]].drop_duplicates(subset=["patient_idx", "days_from_tpx"]),
                "Graft Loss", constant_attribute="Is PNF", value_column="pnfpgd_ind",
            )
        if "glo" in graft_losses.columns:
            _append_timed(graft_losses[["patient_idx", "days_from_tpx", "glo"]].drop_duplicates(), "Graft Loss", constant_attribute="Cause", value_column="glo")
        if "organ" in graft_losses.columns:
            organs = graft_losses[["patient_idx", "days_from_tpx", "organ"]].drop_duplicates().assign(organ=lambda frame: frame["organ"].fillna("Unknown"))
            _append_timed(organs, "Graft Loss", constant_attribute="Organ", value_column="organ")
    _append_timed(store.tables["death_events"], "Death", constant_attribute="Cause", value_column="deathcause")

    # 10. Sort each patient's static & timed buckets chronologically once
    static_sequences = []
    timed_sequences = []
    for patient_index in range(patient_count):
        sorted_static = sorted(static_buckets[patient_index], key=lambda row: (row[0], row[1], row[2]))
        static_sequences.append((
            [row[1] for row in sorted_static],
            [row[3] for row in sorted_static],
            [row[4] for row in sorted_static],
        ))
        sorted_timed = sorted(timed_buckets[patient_index], key=lambda row: (row[0], row[1], row[2], row[3]))
        timed_sequences.append((
            [row[0] for row in sorted_timed],
            [row[2] for row in sorted_timed],
            [row[4] for row in sorted_timed],
            [row[5] for row in sorted_timed],
            [row[1] for row in sorted_timed],
            [row[3] for row in sorted_timed],
        ))

    return static_sequences, timed_sequences, medication_intervals, derived_age_order, active_med_order


def _fit_vocab_and_bins_train_only(
    store: STCSStore,
    static_sequences: List[Tuple[List[str], List[str], List[str]]],
    timed_sequences: List[Tuple[List[int], List[str], List[str], List[str], List[int], List[int]]],
    medication_intervals: List[List[Tuple[int, int, str, str]]],
    train_patient_indices: np.ndarray,
    strict_upper_bounds: Optional[Dict[int, int]] = None,
) -> Tuple[Dict[str, int], Dict[str, Tuple[np.ndarray, np.ndarray, int, float, bool, bool]]]:
    """Fit token vocabulary and empirical quantile bin bounds strictly on training patients."""
    numeric_values_by_attr: Dict[str, List[float]] = defaultdict(list)
    categorical_values_by_attr: Dict[str, List[str]] = defaultdict(list)
    unique_tokens: set[str] = set()

    for raw_index in train_patient_indices:
        patient_index = int(raw_index)
        censor_day = int(store.censor_days_teav[patient_index])
        upper_bound = strict_upper_bounds.get(patient_index) if strict_upper_bounds is not None else None

        static_entities, static_attrs, static_vals = static_sequences[patient_index]
        timed_days, timed_entities, timed_attrs, timed_vals, _, _ = timed_sequences[patient_index]

        entities, attributes, values = list(static_entities), list(static_attrs), list(static_vals)
        if censor_day >= 0 and not np.isnan(store.hospital_start_days[patient_index]):
            hosp_start = store.hospital_start_days[patient_index]
            hosp_stop = store.hospital_stop_days[patient_index]
            effective_stop = float(censor_day) if (np.isnan(hosp_stop) or hosp_stop > censor_day) else hosp_stop
            hosp_duration = 0 if effective_stop < hosp_start else int(effective_stop - hosp_start)
            entities.append("Transplant info")
            attributes.append("Hosp. stay duration so far (days)")
            values.append(str(hosp_duration))

        cutoff = len(timed_days) if upper_bound is None else bisect_right(timed_days, upper_bound - 1)
        entities.extend(timed_entities[:cutoff])
        attributes.extend(timed_attrs[:cutoff])
        values.extend(timed_vals[:cutoff])

        if censor_day >= 0 and not np.isnan(store.birth_years[patient_index]) and (upper_bound is None or censor_day < upper_bound):
            base_age = store.transplant_years[patient_index] - store.birth_years[patient_index]
            elapsed_years = censor_day / 365.25
            entities.extend(["Patient vitals", "Patient vitals"])
            attributes.extend(["Transplant age (years)", "Patient age (years)"])
            values.extend([f"{elapsed_years:.2f}", f"{base_age + elapsed_years:.2f}"])

        for snapshot_day in sorted({0, censor_day}):
            if snapshot_day >= 0 and (upper_bound is None or snapshot_day < upper_bound):
                active_pairs = sorted({
                    (category, drug_name)
                    for start_day, stop_day, category, drug_name in medication_intervals[patient_index]
                    if start_day <= snapshot_day < stop_day
                })
                for category, drug_name in active_pairs:
                    entities.append("Active medication")
                    attributes.append(f"Active ({category})")
                    values.append(drug_name)

        unique_tokens.update(entities)
        unique_tokens.update(attributes)
        for attribute, value_text in zip(attributes, values):
            try:
                numeric_value = float(value_text)
                if np.isfinite(numeric_value):
                    numeric_values_by_attr[attribute].append(numeric_value)
                else:
                    categorical_values_by_attr[attribute].append(str(value_text))
                    unique_tokens.add(str(value_text))
            except (ValueError, TypeError):
                categorical_values_by_attr[attribute].append(str(value_text))
                unique_tokens.add(str(value_text))

    generator = np.random.default_rng(1234)
    bin_bounds: Dict[str, Tuple[np.ndarray, np.ndarray, int, float, bool, bool]] = {}
    for attribute in sorted(set(numeric_values_by_attr) | set(categorical_values_by_attr)):
        numeric_list = numeric_values_by_attr.get(attribute, [])
        numeric_count = len(numeric_list)
        categorical_count = len(categorical_values_by_attr.get(attribute, []))
        if numeric_count > 0 and (numeric_count / float(numeric_count + categorical_count)) >= 0.95 and len(set(numeric_list)) > 10:
            values_array = np.asarray(numeric_list, dtype=np.float64)
            try:
                jitter = generator.uniform(-1e-6, 1e-6, size=values_array.shape)
                intervals = pd.qcut(values_array + jitter, q=len(QUANTILE_BIN_LABELS), duplicates="drop").categories
            except ValueError:
                intervals = pd.cut(values_array, bins=len(QUANTILE_BIN_LABELS)).categories
            bin_lefts = np.asarray(intervals.left, dtype=np.float64)
            bin_rights = np.asarray(intervals.right, dtype=np.float64)
            widths = np.maximum(bin_rights - bin_lefts, 0.0)
            positive_widths = widths[widths > 1e-12]
            median_width = float(np.median(positive_widths)) if len(positive_widths) > 0 else 1.0
            is_right_skewed = bool(len(widths) >= 3 and median_width > 1e-12 and (widths[-1] / median_width) > 2.0)
            is_left_skewed = bool(len(widths) >= 3 and median_width > 1e-12 and (widths[0] / median_width) > 2.0 and not is_right_skewed)
            bin_bounds[attribute] = (bin_lefts, bin_rights, len(intervals), median_width, is_right_skewed, is_left_skewed)
        else:
            for numeric_value in set(numeric_list):
                if np.isfinite(numeric_value):
                    unique_tokens.add(str(int(numeric_value)) if numeric_value == int(numeric_value) else str(numeric_value))

    vocab = {"[PAD]": 0, "[MASK]": 1, "[BOS]": 2, "[EOS]": 3, "[UNK]": 4}
    unique_tokens.update(QUANTILE_BIN_LABELS)
    for token_id, token in enumerate(sorted(unique_tokens), start=len(vocab)):
        vocab[token] = token_id
    return vocab, bin_bounds


class TEAVStore:
    """Portable single-copy pre-tokenized t-EAV store (~5.4 MB per split)."""

    def __init__(
        self,
        manifest: Dict[str, Any],
        cohort_table: pd.DataFrame,
        sequence_arrays: Dict[str, np.ndarray],
        label_arrays: Dict[str, np.ndarray],
    ):
        self.manifest = manifest
        self.cohort_table = cohort_table
        self.sequence_arrays = sequence_arrays
        self.label_arrays = label_arrays

        self.strategy = str(manifest["strategy"])
        self.limit_date = pd.to_datetime(manifest["limit_date"]) if manifest.get("limit_date") else None
        self.vocab = {str(token): int(token_id) for token, token_id in manifest["vocab"].items()}
        self.unknown_token_id = int(self.vocab["[UNK]"])
        self.bin_bounds = {
            attribute: (
                np.asarray(spec["lefts"], dtype=np.float64),
                np.asarray(spec["rights"], dtype=np.float64),
                int(spec["n_bins"]),
                float(spec["median_width"]),
                bool(spec["right_skewed"]),
                bool(spec["left_skewed"]),
            )
            for attribute, spec in manifest["bin_bounds"].items()
        }
        self.horizons = [int(horizon) for horizon in manifest["horizons"]]
        self.default_eval_follow_ups = [int(day) for day in manifest["default_eval_fups"]]
        self.derived_age_order = int(manifest.get("derived_age_order", 13_000_000))
        self.active_med_order = int(manifest.get("active_med_order", 15_000_000))
        self.salient_entity_ids = {
            self.vocab[entity] for entity in manifest.get("salient_entities", []) if entity in self.vocab
        }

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

        self._token_transplant_info = self.vocab.get("Transplant info", self.unknown_token_id)
        self._token_hospital_duration = self.vocab.get("Hosp. stay duration so far (days)", self.unknown_token_id)
        self._token_patient_vitals = self.vocab.get("Patient vitals", self.unknown_token_id)
        self._token_transplant_age = self.vocab.get("Transplant age (years)", self.unknown_token_id)
        self._token_patient_age = self.vocab.get("Patient age (years)", self.unknown_token_id)
        self._token_active_medication = self.vocab.get("Active medication", self.unknown_token_id)

    @classmethod
    def from_store(
        cls,
        store: STCSStore,
        label_engine: LabelEngine,
        split_map: Dict[str, str],
        strategy: str = "random",
        limit_date: Optional[pd.Timestamp] = None,
        follow_up_list: Sequence[Optional[int]] = FOLLOW_UP_LIST,
        horizons: Sequence[int] = HORIZON_LIST,
        min_test_samples: int = MIN_TEST_SAMPLES,
    ) -> "TEAVStore":
        """Build a pre-tokenized portable ``TEAVStore`` for one split strategy."""
        train_patient_keys = {key for key, split in split_map.items() if split == "train"}
        static_sequences, timed_sequences, medication_intervals, derived_age_order, active_med_order = (
            _extract_patient_streams(store, train_patient_keys=train_patient_keys)
        )

        limit_timestamp = pd.to_datetime(limit_date) if limit_date is not None else None
        cohort_table, splits, eval_follow_ups, strict_upper_bounds = store.build_split_cohort_metadata(
            split_map=split_map,
            strategy=strategy,
            limit_date=limit_timestamp,
            follow_up_list=follow_up_list,
            min_test_samples=min_test_samples,
        )

        vocab, bin_bounds = _fit_vocab_and_bins_train_only(
            store, static_sequences, timed_sequences, medication_intervals,
            train_patient_indices=np.flatnonzero(splits == "train"), strict_upper_bounds=strict_upper_bounds,
        )
        unknown_token_id = vocab["[UNK]"]

        patient_count = store.patient_count
        static_offsets, timed_offsets, med_offsets = (
            np.zeros(patient_count + 1, np.int64), np.zeros(patient_count + 1, np.int64), np.zeros(patient_count + 1, np.int64)
        )
        static_entity_ids, static_attr_ids, static_value_ids, static_numeric_values = [], [], [], []
        timed_days, timed_ranks, timed_orders = [], [], []
        timed_entity_ids, timed_attr_ids, timed_value_ids, timed_numeric_values = [], [], [], []
        med_starts, med_stops, med_attr_ids, med_value_ids = [], [], [], []

        for patient_index in range(patient_count):
            for entity, attribute, value in zip(*static_sequences[patient_index]):
                value_id, numeric_value = _tokenize_value(attribute, value, vocab, bin_bounds, unknown_token_id)
                static_entity_ids.append(vocab.get(entity, unknown_token_id))
                static_attr_ids.append(vocab.get(attribute, unknown_token_id))
                static_value_ids.append(value_id); static_numeric_values.append(numeric_value)
            static_offsets[patient_index + 1] = len(static_entity_ids)

            for day, entity, attribute, value, rank, order_id in zip(*timed_sequences[patient_index]):
                value_id, numeric_value = _tokenize_value(attribute, value, vocab, bin_bounds, unknown_token_id)
                timed_days.append(int(day)); timed_ranks.append(int(rank)); timed_orders.append(int(order_id))
                timed_entity_ids.append(vocab.get(entity, unknown_token_id))
                timed_attr_ids.append(vocab.get(attribute, unknown_token_id))
                timed_value_ids.append(value_id); timed_numeric_values.append(numeric_value)
            timed_offsets[patient_index + 1] = len(timed_days)

            for start_day, stop_day, category, drug_name in medication_intervals[patient_index]:
                med_starts.append(int(start_day)); med_stops.append(int(stop_day))
                med_attr_ids.append(vocab.get(f"Active ({category})", unknown_token_id))
                med_value_ids.append(vocab.get(str(drug_name), unknown_token_id))
            med_offsets[patient_index + 1] = len(med_starts)

        sequence_arrays = {
            "static_offsets": static_offsets,
            "static_ent_id": np.asarray(static_entity_ids, dtype=np.int32),
            "static_attr_id": np.asarray(static_attr_ids, dtype=np.int32),
            "static_val_id": np.asarray(static_value_ids, dtype=np.int32),
            "static_val_num": np.asarray(static_numeric_values, dtype=np.float32),
            "timed_offsets": timed_offsets,
            "timed_time": np.asarray(timed_days, dtype=np.int32),
            "timed_rank": np.asarray(timed_ranks, dtype=np.int8),
            "timed_ord": np.asarray(timed_orders, dtype=np.int64),
            "timed_ent_id": np.asarray(timed_entity_ids, dtype=np.int32),
            "timed_attr_id": np.asarray(timed_attr_ids, dtype=np.int32),
            "timed_val_id": np.asarray(timed_value_ids, dtype=np.int32),
            "timed_val_num": np.asarray(timed_numeric_values, dtype=np.float32),
            "med_offsets": med_offsets,
            "med_start": np.asarray(med_starts, dtype=np.int32),
            "med_stop": np.asarray(med_stops, dtype=np.int32),
            "med_attr_id": np.asarray(med_attr_ids, dtype=np.int32),
            "med_val_id": np.asarray(med_value_ids, dtype=np.int32),
        }

        manifest = {
            "format": FORMAT_VERSION,
            "strategy": strategy,
            "limit_date": limit_timestamp.strftime("%Y-%m-%d") if limit_timestamp is not None else None,
            "vocab": vocab,
            "bin_bounds": {
                attribute: {
                    "lefts": [float(val) for val in spec[0]],
                    "rights": [float(val) for val in spec[1]],
                    "n_bins": int(spec[2]),
                    "median_width": float(spec[3]),
                    "right_skewed": bool(spec[4]),
                    "left_skewed": bool(spec[5]),
                }
                for attribute, spec in bin_bounds.items()
            },
            "bin_labels": list(QUANTILE_BIN_LABELS),
            "horizons": [int(horizon) for horizon in horizons],
            "default_eval_fups": eval_follow_ups,
            "salient_entities": sorted(GLOBAL_SALIENT_ENTITIES),
            "include_active_meds": True,
            "derived_age_order": int(derived_age_order),
            "active_med_order": int(active_med_order),
            "pathogen_groups": list(PATHOGEN_GROUPS.keys()),
            "group_to_category": dict(GROUP_TO_CATEGORY),
        }
        return cls(
            manifest=manifest,
            cohort_table=cohort_table,
            sequence_arrays=sequence_arrays,
            label_arrays=dict(label_engine.event_keys),
        )

    def save(self, output_dir: str | Path) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        self.cohort_table.to_parquet(output_dir / "cohort.parquet", index=False)
        np.savez_compressed(output_dir / "sequences.npz", **self.sequence_arrays)
        np.savez_compressed(output_dir / "labels.npz", **self.label_arrays)
        return output_dir

    @classmethod
    def load(cls, store_dir: str | Path) -> "TEAVStore":
        store_path = Path(store_dir)
        manifest = json.loads((store_path / "manifest.json").read_text(encoding="utf-8"))
        cohort_table = pd.read_parquet(store_path / "cohort.parquet")
        with np.load(store_path / "sequences.npz", allow_pickle=False) as sequences_archive:
            sequence_arrays = {key: sequences_archive[key] for key in sequences_archive.files}
        with np.load(store_path / "labels.npz", allow_pickle=False) as labels_archive:
            label_arrays = {key: labels_archive[key] for key in labels_archive.files}
        return cls(manifest=manifest, cohort_table=cohort_table, sequence_arrays=sequence_arrays, label_arrays=label_arrays)

    def build_tokenized_sequence(
        self,
        patient_index: int,
        max_time_inclusive: Optional[int],
        derived_day: int,
        strict_upper_bound: Optional[int] = None,
        max_length: int = 1022,
        use_global_salience_truncation: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Slice CSR arrays up to ``max_time_inclusive``, inject landmark-derived rows, and truncate."""
        arrays = self.sequence_arrays
        static_start, static_end = int(arrays["static_offsets"][patient_index]), int(arrays["static_offsets"][patient_index + 1])
        timed_start, timed_end = int(arrays["timed_offsets"][patient_index]), int(arrays["timed_offsets"][patient_index + 1])

        static_entities = arrays["static_ent_id"][static_start:static_end]
        static_attrs = arrays["static_attr_id"][static_start:static_end]
        static_values = arrays["static_val_id"][static_start:static_end]
        static_nums = arrays["static_val_num"][static_start:static_end]

        if derived_day >= 0 and not np.isnan(self.hospital_start_days[patient_index]):
            hosp_start, hosp_stop = self.hospital_start_days[patient_index], self.hospital_stop_days[patient_index]
            effective_stop = float(derived_day) if (np.isnan(hosp_stop) or hosp_stop > derived_day) else hosp_stop
            hosp_duration = 0 if effective_stop < hosp_start else int(effective_stop - hosp_start)
            value_id, numeric_value = _tokenize_value(
                "Hosp. stay duration so far (days)", str(hosp_duration), self.vocab, self.bin_bounds, self.unknown_token_id
            )
            static_entities = np.append(static_entities, np.int32(self._token_transplant_info))
            static_attrs = np.append(static_attrs, np.int32(self._token_hospital_duration))
            static_values = np.append(static_values, np.int32(value_id))
            static_nums = np.append(static_nums, np.float32(numeric_value))
        static_days = np.zeros(len(static_entities), dtype=np.float32)

        all_timed_days = arrays["timed_time"][timed_start:timed_end]
        cutoff = int(np.searchsorted(all_timed_days, max_time_inclusive, side="right")) if max_time_inclusive is not None else len(all_timed_days)
        if strict_upper_bound is not None:
            cutoff = min(cutoff, int(np.searchsorted(all_timed_days, strict_upper_bound - 1, side="right")))

        sliced_days = all_timed_days[:cutoff]
        sliced_ranks, sliced_orders = arrays["timed_rank"][timed_start : timed_start + cutoff], arrays["timed_ord"][timed_start : timed_start + cutoff]
        sliced_entities, sliced_attrs = arrays["timed_ent_id"][timed_start : timed_start + cutoff], arrays["timed_attr_id"][timed_start : timed_start + cutoff]
        sliced_values, sliced_nums = arrays["timed_val_id"][timed_start : timed_start + cutoff], arrays["timed_val_num"][timed_start : timed_start + cutoff]

        injected_by_day: Dict[int, List[Tuple[int, int, int, int, int, float]]] = {}
        if derived_day >= 0 and not np.isnan(self.birth_years[patient_index]) and (strict_upper_bound is None or derived_day < strict_upper_bound):
            base_age, elapsed_years = self.transplant_years[patient_index] - self.birth_years[patient_index], derived_day / 365.25
            tpx_age_id, tpx_age_num = _tokenize_value("Transplant age (years)", f"{elapsed_years:.2f}", self.vocab, self.bin_bounds, self.unknown_token_id)
            pat_age_id, pat_age_num = _tokenize_value("Patient age (years)", f"{base_age + elapsed_years:.2f}", self.vocab, self.bin_bounds, self.unknown_token_id)
            injected_by_day.setdefault(derived_day, []).extend([
                (1, self.derived_age_order, self._token_patient_vitals, self._token_transplant_age, tpx_age_id, tpx_age_num),
                (1, self.derived_age_order + 1, self._token_patient_vitals, self._token_patient_age, pat_age_id, pat_age_num),
            ])

        med_start_idx, med_end_idx = int(arrays["med_offsets"][patient_index]), int(arrays["med_offsets"][patient_index + 1])
        if med_end_idx > med_start_idx:
            med_starts, med_stops = arrays["med_start"][med_start_idx:med_end_idx], arrays["med_stop"][med_start_idx:med_end_idx]
            med_attrs, med_values = arrays["med_attr_id"][med_start_idx:med_end_idx], arrays["med_val_id"][med_start_idx:med_end_idx]
            for snapshot_day in ([derived_day] if max_time_inclusive is not None else sorted({0, derived_day})):
                if snapshot_day >= 0 and (strict_upper_bound is None or snapshot_day < strict_upper_bound):
                    active_mask = (med_starts <= snapshot_day) & (med_stops > snapshot_day)
                    if active_mask.any():
                        active_pairs = sorted({(int(attr), int(val)) for attr, val in zip(med_attrs[active_mask], med_values[active_mask])})
                        injected_by_day.setdefault(snapshot_day, []).extend(
                            (3, self.active_med_order + offset, self._token_active_medication, attr_id, val_id, float("nan"))
                            for offset, (attr_id, val_id) in enumerate(active_pairs)
                        )

        day_parts, entity_parts, attr_parts, value_parts, num_parts = [static_days], [static_entities], [static_attrs], [static_values], [static_nums]
        cursor = 0
        for inject_day in sorted(injected_by_day):
            day_left = max(cursor, int(np.searchsorted(sliced_days, inject_day, side="left")))
            day_right = max(day_left, int(np.searchsorted(sliced_days, inject_day, side="right")))
            if day_left > cursor:
                day_parts.append(sliced_days[cursor:day_left].astype(np.float32))
                entity_parts.append(sliced_entities[cursor:day_left]); attr_parts.append(sliced_attrs[cursor:day_left])
                value_parts.append(sliced_values[cursor:day_left]); num_parts.append(sliced_nums[cursor:day_left])
            merged_rows = sorted(
                [(int(sliced_ranks[p]), int(sliced_orders[p]), int(sliced_entities[p]), int(sliced_attrs[p]), int(sliced_values[p]), float(sliced_nums[p])) for p in range(day_left, day_right)]
                + injected_by_day[inject_day],
                key=lambda row: (row[0], row[2], row[1]),
            )
            merged_count = len(merged_rows)
            day_parts.append(np.full(merged_count, float(inject_day), dtype=np.float32))
            entity_parts.append(np.fromiter((row[2] for row in merged_rows), dtype=np.int32, count=merged_count))
            attr_parts.append(np.fromiter((row[3] for row in merged_rows), dtype=np.int32, count=merged_count))
            value_parts.append(np.fromiter((row[4] for row in merged_rows), dtype=np.int32, count=merged_count))
            num_parts.append(np.fromiter((row[5] for row in merged_rows), dtype=np.float32, count=merged_count))
            cursor = day_right

        if cursor < cutoff:
            day_parts.append(sliced_days[cursor:cutoff].astype(np.float32))
            entity_parts.append(sliced_entities[cursor:cutoff]); attr_parts.append(sliced_attrs[cursor:cutoff])
            value_parts.append(sliced_values[cursor:cutoff]); num_parts.append(sliced_nums[cursor:cutoff])

        days_out = np.concatenate(day_parts)
        entities_out = np.concatenate(entity_parts).astype(np.int64)
        attrs_out = np.concatenate(attr_parts).astype(np.int64)
        values_out = np.concatenate(value_parts).astype(np.int64)
        nums_out = np.concatenate(num_parts).astype(np.float32)

        if use_global_salience_truncation and max_length > 0 and len(days_out) > max_length:
            total_length = len(days_out)
            head_budget, salient_budget = min(128, max(1, max_length // 4)), 192
            middle_end = total_length - max(1, max_length - head_budget - salient_budget)
            salient_middle = [pos for pos in range(head_budget, middle_end) if int(entities_out[pos]) in self.salient_entity_ids][-salient_budget:]
            tail_start = total_length - (max_length - head_budget - len(salient_middle))
            salient_middle = [pos for pos in salient_middle if pos < tail_start]
            keep = np.concatenate([np.arange(head_budget, dtype=np.int64), np.asarray(salient_middle, dtype=np.int64), np.arange(tail_start, total_length, dtype=np.int64)])
            days_out, entities_out, attrs_out, values_out, nums_out = days_out[keep], entities_out[keep], attrs_out[keep], values_out[keep], nums_out[keep]

        return {"days_since_tpx": days_out, "entity_id": entities_out, "attribute_id": attrs_out, "value_id": values_out, "value_num": nums_out}

    def compute_labels_batch(
        self,
        patient_indices: np.ndarray,
        landmark_days: np.ndarray,
        split: str,
        label_keys: Optional[Sequence[str]] = None,
    ) -> Dict[str, np.ndarray]:
        """Compute requested binary & survival labels with strict temporal freeze."""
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
            event_keys=self.label_arrays,
            horizons=self.horizons,
            pathogen_groups=self.manifest["pathogen_groups"],
            group_to_category=self.manifest["group_to_category"],
            label_keys=label_keys,
            prefixed=True,
            days_to_limit=limit_days,
        )


class TEAVDataset(TorchDataset):
    """On-the-fly PyTorch Dataset backed by ``TEAVStore``."""

    def __init__(
        self,
        store: TEAVStore,
        split: str = "train",
        mode: str = "random_landmark",
        fixed_follow_ups: Optional[List[int]] = None,
        label_keys: Optional[List[str]] = None,
        max_length: int = 1022,
        use_global_salience_truncation: bool = True,
        max_follow_up_cap: int = 3600,
        stride_days: int = 30,
        drop_unlabeled: bool = False,
        target_undersampling_ratio: Optional[float] = None,
        seed: int = 1234,
    ):
        assert mode in ("pretraining", "fixed_grid", "random_landmark")
        self.store, self.split, self.mode = store, split, mode
        self.fixed_follow_ups = list(fixed_follow_ups) if fixed_follow_ups is not None else list(store.default_eval_follow_ups)
        self.label_keys = list(label_keys) if label_keys is not None else None
        self.max_length, self.use_global_salience_truncation = int(max_length), bool(use_global_salience_truncation)
        self.max_follow_up_cap, self.stride_days = int(max_follow_up_cap), max(1, int(stride_days))
        self.drop_unlabeled, self.target_undersampling_ratio, self.seed = bool(drop_unlabeled), target_undersampling_ratio, int(seed)

        self._split_patient_indices = np.flatnonzero(store.splits == split)
        self._patient_indices = np.empty(0, dtype=np.int64)
        self._landmark_days = np.empty(0, dtype=np.int64)
        self._labels: Dict[str, np.ndarray] = {}
        self._fixed_epoch_length: Optional[int] = None
        self.epoch = 0
        self._build_epoch_schedule(epoch=0)

    def _build_epoch_schedule(self, epoch: int) -> None:
        self.epoch = int(epoch)
        if self.mode == "pretraining":
            self._patient_indices = self._split_patient_indices.astype(np.int64)
            self._landmark_days = np.full(len(self._split_patient_indices), -1, dtype=np.int64)
            self._labels = {}
            return

        patient_indices, landmark_days = sample_landmarks(
            splits=self.store.splits,
            max_allowed_follow_up=self.store.max_allowed_follow_up,
            split=self.split,
            mode=self.mode,
            fixed_follow_ups=self.fixed_follow_ups,
            stride_days=self.stride_days,
            max_follow_up_cap=self.max_follow_up_cap,
            seed=self.seed + 1009 * epoch,
        )

        labels = (
            self.store.compute_labels_batch(patient_indices, landmark_days, split=self.split, label_keys=self.label_keys)
            if len(patient_indices) > 0
            else {}
        )
        if len(patient_indices) > 0 and self.label_keys and all(key in labels for key in self.label_keys):
            label_matrix = np.stack([labels[key] for key in self.label_keys], axis=1)
            keep_indices = np.arange(len(patient_indices), dtype=np.int64)
            if self.drop_unlabeled:
                keep_indices = keep_indices[(label_matrix != -100).any(axis=1)]
            if self.split == "train" and self.target_undersampling_ratio is not None and len(keep_indices) > 0:
                undersample_rng = np.random.default_rng(self.seed + 7919 * epoch + 17)
                month_bins = landmark_days[keep_indices] // 30
                sort_order = np.argsort(month_bins, kind="mergesort")
                _, bin_boundaries = np.unique(month_bins[sort_order], return_index=True)
                balanced_chunks = []
                for bin_positions in np.split(sort_order, bin_boundaries[1:]):
                    bin_indices = keep_indices[bin_positions]
                    bin_labels = label_matrix[bin_indices]
                    any_positive = bin_labels.max(axis=1) == 1
                    all_unlabeled = (bin_labels == -100).all(axis=1)
                    positives = bin_indices[any_positive & ~all_unlabeled]
                    negatives = bin_indices[~any_positive & ~all_unlabeled]
                    unlabeled = bin_indices[all_unlabeled]
                    majority, minority = (negatives, positives) if len(positives) < len(negatives) else (positives, negatives)
                    majority_cap = int(len(minority) * float(self.target_undersampling_ratio))
                    if len(majority) > majority_cap:
                        majority = undersample_rng.choice(majority, size=majority_cap, replace=False)
                    merged = np.concatenate([majority, minority, unlabeled])
                    undersample_rng.shuffle(merged)
                    balanced_chunks.append(merged)
                keep_indices = np.concatenate(balanced_chunks) if balanced_chunks else np.empty(0, dtype=np.int64)
            if self.mode == "random_landmark" and self._fixed_epoch_length is not None and len(keep_indices) > 0:
                length_rng = np.random.default_rng(self.seed + 31337 * epoch)
                if len(keep_indices) > self._fixed_epoch_length:
                    keep_indices = length_rng.choice(keep_indices, size=self._fixed_epoch_length, replace=False)
                elif len(keep_indices) < self._fixed_epoch_length:
                    extra = length_rng.choice(keep_indices, size=self._fixed_epoch_length - len(keep_indices), replace=True)
                    keep_indices = np.concatenate([keep_indices, extra])
            patient_indices = patient_indices[keep_indices]
            landmark_days = landmark_days[keep_indices]
            labels = {key: values[keep_indices] for key, values in labels.items()}

        if self.mode == "random_landmark" and self._fixed_epoch_length is None:
            self._fixed_epoch_length = len(patient_indices)
        self._patient_indices = patient_indices
        self._landmark_days = landmark_days
        self._labels = labels

    def set_epoch(self, epoch: int) -> None:
        if self.mode == "random_landmark":
            self._build_epoch_schedule(epoch)

    def __len__(self) -> int:
        return len(self._patient_indices)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        patient_index = int(self._patient_indices[index])
        landmark_day = int(self._landmark_days[index])
        if self.mode == "pretraining":
            limit_days = int(self.store.days_to_limit[patient_index])
            strict_bound = limit_days if limit_days < int(NO_LIMIT_SENTINEL // 2) else None
            sample = self.store.build_tokenized_sequence(
                patient_index,
                max_time_inclusive=None,
                derived_day=int(self.store.censor_days[patient_index]),
                strict_upper_bound=strict_bound,
                max_length=self.max_length,
                use_global_salience_truncation=self.use_global_salience_truncation,
            )
        else:
            sample = self.store.build_tokenized_sequence(
                patient_index,
                max_time_inclusive=landmark_day,
                derived_day=landmark_day,
                strict_upper_bound=None,
                max_length=self.max_length,
                use_global_salience_truncation=self.use_global_salience_truncation,
            )
        sample["fup"] = landmark_day
        sample["patientid"] = str(self.store.patient_ids[patient_index])
        sample["patientkey"] = str(self.store.patient_keys[patient_index])
        sample["split"] = self.split
        for label_name, label_array in self._labels.items():
            sample[label_name] = int(label_array[index])
        return sample
