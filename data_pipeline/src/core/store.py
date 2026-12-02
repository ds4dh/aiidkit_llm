"""
STCSStore: Single-pass canonical data store for the Swiss Transplant Cohort Study (STCS).

Subclasses ``FastEHR.database.SQLiteDataCollector`` so the optional SQLite export is
directly compatible with ``FastEHR.dataloader.FoundationalDataModule``, while
materializing clean, pre-validated per-domain clinical tables once for ``teav``,
``classic_ml``, and ``longitudinal`` dataset construction.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from FastEHR.database.collector import SQLiteDataCollector

from src.core.constants import (
    BANFF_SCORE_COLUMNS,
    CENSORING_STRATEGIES,
    DATASET_VERSION,
    GLOBAL_SENTINELS,
    IMPUTE_STOP_CATEGORIES,
    INFECTION_REGISTRY,
    INVALID_STRINGS,
    MAX_TPX_AGE,
    MAX_TPX_DATE,
    MIN_CLOSED_MED_RECORDS,
    MIN_FOLLOW_UP_DAYS,
    MIN_TPX_AGE,
    MIN_TPX_DATE,
    REJECTION_TREATMENT_GROUPS,
    REJECTION_TREATMENT_IGNORE,
    SEROLOGY_MAPPING,
    SPLIT_RANDOM_SEED,
    SPLIT_RATIOS,
    SPLIT_TEST_CENTER,
    SUBSTANCE_USE_MAPPING,
    VALIDATION_REGISTRY,
    pos_to_int,
    test_to_symbol,
)
from src.core.labels import INF_DAY, NO_LIMIT_SENTINEL

warnings.filterwarnings("ignore")


def to_safe_datetime(
    values: pd.Series | pd.Timestamp | Any,
    min_year: int = 1900,
) -> pd.Series | pd.Timestamp:
    """Convert dates to datetime, coercing invalid or ancient years to NaT."""
    parsed = pd.to_datetime(values, errors="coerce")
    if isinstance(parsed, pd.Series):
        return parsed.where(parsed.dt.year >= min_year, pd.NaT)
    return parsed if (pd.notna(parsed) and parsed.year >= min_year) else pd.NaT


def validate_dataframe(
    dataframe: pd.DataFrame,
    rule_key: str,
    value_column: str = "result",
    mapping_column: str = "test",
) -> pd.DataFrame:
    """Apply clinical validation, sentinel replacement, and range filtering rules."""
    if rule_key not in VALIDATION_REGISTRY or dataframe.empty:
        return dataframe

    cleaned = dataframe.copy()
    rules = VALIDATION_REGISTRY[rule_key]
    defaults = rules.get("defaults", {})
    sentinels = rules.get("sentinels", GLOBAL_SENTINELS)
    transform_columns = rules.get("transform_cols", [])
    transform_function = rules.get("transform_func")

    if transform_columns and transform_function:
        for column in transform_columns:
            if column in cleaned.columns:
                cleaned[column] = cleaned[column].map(transform_function)

    if mapping_column in cleaned.columns and "mapping" in rules:
        mapped_names = cleaned[mapping_column].map(rules["mapping"])
        cleaned[mapping_column] = mapped_names.where(mapped_names.notna(), cleaned[mapping_column])

    for column, default_value in defaults.items():
        if column in cleaned.columns:
            invalid_mask = cleaned[column].isin(sentinels) | cleaned[column].isna()
            cleaned.loc[invalid_mask, column] = default_value

    if value_column in cleaned.columns:
        numeric_values = pd.to_numeric(cleaned[value_column], errors="coerce")
        min_value = rules.get("min_val", -9000)
        max_value = rules.get("max_val", float("inf"))
        valid_mask = (
            (numeric_values >= min_value)
            & (numeric_values <= max_value)
            & (~cleaned[value_column].isin(sentinels))
        )
        return cleaned[valid_mask].copy()

    return cleaned


def _extract_static_fields(record: dict, field_names: List[str], rule_key: str) -> Dict[str, Any]:
    """Extract and normalize static fields from a single patient/donor record."""
    if not record:
        return {}
    rules = VALIDATION_REGISTRY.get(rule_key, {})
    mapping_rules = rules.get("mapping", {})
    default_rules = rules.get("defaults", {})
    non_nan_sentinels = [sentinel for sentinel in GLOBAL_SENTINELS if pd.notna(sentinel)]

    extracted: Dict[str, Any] = {}
    for field_name in field_names:
        raw_value = record.get(field_name, None)
        is_sentinel = False
        if raw_value is not None and not (isinstance(raw_value, float) and np.isnan(raw_value)):
            for sentinel in non_nan_sentinels:
                try:
                    if raw_value == sentinel:
                        is_sentinel = True
                        break
                except Exception:
                    pass
        if pd.isna(raw_value) or str(raw_value).lower() in INVALID_STRINGS or is_sentinel:
            if field_name in default_rules:
                raw_value = default_rules[field_name]
            else:
                continue

        if field_name in mapping_rules:
            rule = mapping_rules[field_name]
            if isinstance(rule, tuple):
                display_name, converter = rule
                raw_value = converter(raw_value)
            else:
                display_name = rule
            extracted[display_name] = raw_value
        else:
            extracted[field_name] = raw_value
    return extracted


def _sanitize_sql_identifier(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(name)).strip("_")
    return cleaned[:50] or "unknown"


class STCSStore(SQLiteDataCollector):
    """Canonical STCS store loading raw Parquet tables once and exposing clean clinical streams."""

    def __init__(
        self,
        input_dir: str | Path,
        db_path: Optional[str | Path] = None,
        min_follow_up_days: int = MIN_FOLLOW_UP_DAYS,
        min_transplant_age: int = MIN_TPX_AGE,
        max_transplant_age: int = MAX_TPX_AGE,
        min_transplant_date: str = MIN_TPX_DATE,
        max_transplant_date: str = MAX_TPX_DATE,
    ):
        self.input_dir = Path(input_dir)
        self.version = DATASET_VERSION
        self.min_follow_up_days = min_follow_up_days
        self.min_transplant_age = min_transplant_age
        self.max_transplant_age = max_transplant_age
        self.min_transplant_date = min_transplant_date
        self.max_transplant_date = max_transplant_date

        super().__init__(db_path=str(db_path) if db_path is not None else ":memory:")

        self._raw_tables: Dict[str, pd.DataFrame] = {}
        self._all_validated_medications: pd.DataFrame = pd.DataFrame()
        self._cohort_base_medications: pd.DataFrame = pd.DataFrame()

        self.cohort_table: pd.DataFrame = pd.DataFrame()
        self.patient_to_index: Dict[str, int] = {}
        self.split_limit_date: Optional[pd.Timestamp] = None
        self.center_to_practice_id: Dict[str, int] = {}

        self.tables: Dict[str, pd.DataFrame] = {}
        self.static_groups: Dict[str, List[Dict[str, Any]]] = {}

        self.patient_count: int = 0
        self.censor_days_teav: np.ndarray = np.array([], dtype=np.int64)
        self.censor_days_longitudinal: np.ndarray = np.array([], dtype=np.int64)
        self.death_days: np.ndarray = np.array([], dtype=np.int64)
        self.graft_loss_days: np.ndarray = np.array([], dtype=np.int64)
        self.hospital_start_days: np.ndarray = np.array([], dtype=np.float64)
        self.hospital_stop_days: np.ndarray = np.array([], dtype=np.float64)
        self.birth_years: np.ndarray = np.array([], dtype=np.float64)
        self.transplant_years: np.ndarray = np.array([], dtype=np.float64)

        self._build_all()

    def _read_raw_table(self, table_name: str) -> pd.DataFrame:
        if table_name not in self._raw_tables:
            parquet_path = self.input_dir / f"{table_name}.parquet"
            if not parquet_path.exists():
                raise FileNotFoundError(f"Missing raw parquet table: {parquet_path}")
            self._raw_tables[table_name] = pd.read_parquet(parquet_path)
        return self._raw_tables[table_name]

    def _build_all(self) -> None:
        self._build_cohort()
        self._build_event_tables()
        self._build_static_groups()
        self._raw_tables.clear()

    def _build_cohort(self) -> None:
        organ_table = self._read_raw_table("Organ")
        consent_table = self._read_raw_table("Consent")
        patient_table = self._read_raw_table("Patient")
        stop_table = self._read_raw_table("Stop")
        graft_loss_table = self._read_raw_table("GraftLoss")
        admin_table = self._read_raw_table("Admin")
        transplant_table = self._read_raw_table("Transplantation")

        consented_patients = list(
            set(consent_table.loc[consent_table["consent_status"] == "Present", "patientkey"])
            - set(consent_table.loc[consent_table["consent_status"] == "Withdrawal", "patientkey"])
        )
        cohort = organ_table[
            (organ_table["organ"] == "Kidney") & (organ_table["patientkey"].isin(consented_patients))
        ].copy()

        patient_columns = [
            "patientkey", "patid", "sex", "yob", "bg", "ethnicity",
            "pre_tpx_count", "pre_organ_count", "istreat",
        ]
        cohort = cohort.merge(patient_table[patient_columns], on="patientkey")
        cohort["tpx_date"] = to_safe_datetime(cohort["tpxdate"], min_year=2000)
        cohort = cohort.dropna(subset=["tpx_date"])
        cohort["tpx_year"] = cohort["tpx_date"].dt.year

        cohort = cohort[
            (cohort["tpx_age"] >= self.min_transplant_age)
            & (cohort["tpx_age"] <= self.max_transplant_age)
            & (cohort["tpx_date"] >= self.min_transplant_date)
            & (cohort["tpx_date"] <= self.max_transplant_date)
        ]
        cohort = cohort.sort_values(["patientkey", "tpx_date"]).groupby("patientkey").head(1).reset_index(drop=True)

        transplant_columns = [
            "soaskey", "hospital_startdate", "hospital_stopdate", "urgentlisting",
            "pre_tpxspecific_count", "virtual_based_tpx", "abocomp", "sumhlamismatch",
            "hlaamismatch", "hlabmismatch", "hlacmismatch", "hladqbmismatch",
            "hladpbmismatch", "hladrb1mismatch", "hladrb35mismatch",
            "listingtpx", "organ_count", "tpx_resec", "tpx_order",
        ]
        cohort = cohort.merge(
            transplant_table[transplant_columns].drop_duplicates(subset=["soaskey"]),
            on="soaskey",
            how="left",
        )

        deaths = (
            stop_table[stop_table["out"] == "Death"][["patientkey", "date"]]
            .rename(columns={"date": "death_date"})
            .sort_values("death_date")
            .drop_duplicates("patientkey")
        )
        graft_losses = (
            graft_loss_table[["soaskey", "date"]]
            .rename(columns={"date": "graft_loss_date"})
            .sort_values("graft_loss_date")
            .drop_duplicates("soaskey")
        )
        cohort = cohort.merge(deaths, on="patientkey", how="left").merge(graft_losses, on="soaskey", how="left")
        cohort["death_date"] = to_safe_datetime(cohort["death_date"])
        cohort["graft_loss_date"] = to_safe_datetime(cohort["graft_loss_date"])

        invalid_graft_loss = cohort["graft_loss_date"].notna() & (cohort["graft_loss_date"] <= cohort["tpx_date"])
        cohort.loc[invalid_graft_loss, "graft_loss_date"] = pd.NaT

        extraction_date = to_safe_datetime(admin_table["extraction_date"]).iloc[0]
        cohort["censor_date_teav"] = cohort[CENSORING_STRATEGIES["teav"]].min(axis=1).fillna(extraction_date)
        cohort["censor_date_long"] = cohort[CENSORING_STRATEGIES["longitudinal"]].min(axis=1).fillna(extraction_date)
        cohort["censor_date"] = cohort["censor_date_teav"]
        cohort["follow_up"] = (cohort["censor_date_teav"] - cohort["tpx_date"]).dt.days
        cohort = cohort[cohort["follow_up"] >= self.min_follow_up_days].reset_index(drop=True)

        cohort["hospital_start_dt"] = to_safe_datetime(cohort["hospital_startdate"], min_year=1950)
        cohort["hospital_stop_dt"] = to_safe_datetime(cohort["hospital_stopdate"], min_year=1950)
        cohort["death_date_1950"] = to_safe_datetime(cohort["death_date"], min_year=1950)
        cohort["graft_loss_date_1950"] = to_safe_datetime(cohort["graft_loss_date"], min_year=1950)
        cohort["patient_idx"] = np.arange(len(cohort), dtype=np.int64)

        self.cohort_table = cohort
        self.patient_count = len(cohort)
        self.patient_to_index = {str(key): index for index, key in enumerate(cohort["patientkey"].tolist())}
        self.censor_days_teav = (cohort["censor_date_teav"] - cohort["tpx_date"]).dt.days.to_numpy(dtype=np.int64)
        self.censor_days_longitudinal = (
            (cohort["censor_date_long"] - cohort["tpx_date"]).dt.days.to_numpy(dtype=np.int64)
        )
        self.death_days = (
            (cohort["death_date_1950"] - cohort["tpx_date"]).dt.days.fillna(INF_DAY).to_numpy(dtype=np.int64)
        )
        self.graft_loss_days = (
            (cohort["graft_loss_date_1950"] - cohort["tpx_date"]).dt.days.fillna(INF_DAY).to_numpy(dtype=np.int64)
        )
        self.hospital_start_days = (cohort["hospital_start_dt"] - cohort["tpx_date"]).dt.days.to_numpy(dtype=np.float64)
        self.hospital_stop_days = (cohort["hospital_stop_dt"] - cohort["tpx_date"]).dt.days.to_numpy(dtype=np.float64)
        self.birth_years = pd.to_numeric(cohort["yob"], errors="coerce").to_numpy(dtype=np.float64)
        self.transplant_years = cohort["tpx_date"].dt.year.to_numpy(dtype=np.float64)

        self._cohort_lookup = cohort[["patientkey", "patient_idx", "soaskey", "donorkey", "tpx_date"]].copy()

    def _attach_cohort(
        self,
        dataframe: pd.DataFrame,
        date_column: Optional[str] = None,
        fill_missing_date: bool = False,
        validation_key: Optional[str] = None,
        value_column: str = "result",
        mapping_column: str = "test",
    ) -> pd.DataFrame:
        """Restrict a raw table to cohort patients, compute ``days_from_tpx``, and validate."""
        if dataframe.empty or "patientkey" not in dataframe.columns:
            return pd.DataFrame()
        joined = dataframe.merge(
            self._cohort_lookup[["patientkey", "patient_idx", "tpx_date"]],
            on="patientkey",
            how="inner",
        )
        if joined.empty:
            return joined
        if date_column is not None:
            joined[date_column] = to_safe_datetime(joined[date_column], min_year=1900)
            if fill_missing_date:
                joined[date_column] = joined[date_column].fillna(joined["tpx_date"])
            joined = joined.dropna(subset=[date_column])
            joined["days_from_tpx"] = (joined[date_column] - joined["tpx_date"]).dt.days.astype("int64")
            joined = joined.sort_values(["patient_idx", "days_from_tpx"], kind="mergesort")
        if validation_key is not None:
            joined = validate_dataframe(
                joined, validation_key, value_column=value_column, mapping_column=mapping_column
            )
        return joined.reset_index(drop=True)

    def _compute_medication_durations(
        self,
        train_patient_keys: Optional[set] = None,
    ) -> Tuple[pd.Series, pd.Series]:
        """Compute median closed-record durations per drug and category (fit strictly on training patients)."""
        records = self._all_validated_medications
        if train_patient_keys is not None:
            records = records[records["patientkey"].astype(str).isin(train_patient_keys)]
        records = records.dropna(subset=["duration_days"])
        records = records[records["duration_days"] >= 0]
        if records.empty:
            return pd.Series(dtype=float), pd.Series(dtype=float)
        by_drug_summary = records.groupby("name")["duration_days"].agg(["median", "size"])
        return (
            by_drug_summary.loc[by_drug_summary["size"] >= MIN_CLOSED_MED_RECORDS, "median"],
            records.groupby("drug_category")["duration_days"].median(),
        )

    def get_medications_for_train_keys(self, train_patient_keys: Optional[set] = None) -> pd.DataFrame:
        """Return cohort medications with missing stop days imputed from training-split medians."""
        medications = self._cohort_base_medications.copy()
        if medications.empty:
            return medications
        median_by_drug, median_by_category = self._compute_medication_durations(train_patient_keys=train_patient_keys)
        needs_imputation = medications["stop_day"].isna() & medications["drug_category"].isin(IMPUTE_STOP_CATEGORIES)
        medications["stop_day_imputed"] = needs_imputation.astype("int8")
        if needs_imputation.any():
            imputed_duration = (
                medications.loc[needs_imputation, "name"]
                .map(median_by_drug)
                .fillna(medications.loc[needs_imputation, "drug_category"].map(median_by_category))
                .fillna(1.0)
                .astype(float)
            )
            medications.loc[needs_imputation, "stop_day"] = (
                medications.loc[needs_imputation, "start_day"].astype(float) + imputed_duration
            ).round().astype("Int64")
        return medications.sort_values(["patient_idx", "start_day"], kind="mergesort").reset_index(drop=True)

    def _build_event_tables(self) -> None:
        # Labs, indexes, serology, virology
        self.tables["patient_labs"] = self._attach_cohort(self._read_raw_table("PatientLab"), date_column="date", validation_key="patient_labs")
        self.tables["organ_labs"] = self._attach_cohort(self._read_raw_table("OrganLab"), date_column="date", validation_key="organ_labs")

        patient_indexes = self._attach_cohort(
            self._read_raw_table("PatientIndex"), date_column="date", validation_key="patient_indexes", value_column="index_value", mapping_column="index"
        )
        if not patient_indexes.empty:
            patient_indexes = patient_indexes.rename(columns={"index": "test", "index_value": "result"})
        self.tables["patient_indexes"] = patient_indexes

        patient_serology = self._attach_cohort(self._read_raw_table("PatientSerology"), date_column="date")
        if not patient_serology.empty:
            patient_serology["result"] = patient_serology["result"].apply(pos_to_int)
            patient_serology = validate_dataframe(patient_serology, "serology")
        self.tables["patient_serology"] = patient_serology
        self.tables["patient_virology"] = self._attach_cohort(self._read_raw_table("Virology"), date_column="date", validation_key="virology")

        # Vitals and categorical substance use from PatientLongitudinal
        patient_longitudinal = self._attach_cohort(self._read_raw_table("PatientLongitudinal"), date_column="assdate")
        if not patient_longitudinal.empty:
            vital_columns = [col for col in ["weight", "height", "bmi", "dbp", "sbp"] if col in patient_longitudinal.columns]
            vitals = patient_longitudinal.melt(
                id_vars=["patient_idx", "patientkey", "days_from_tpx"],
                value_vars=vital_columns,
                var_name="test",
                value_name="result",
            ).dropna(subset=["result"])
            vitals = validate_dataframe(vitals, "vital_signs")
            self.tables["vital_signs"] = vitals.sort_values(
                ["patient_idx", "days_from_tpx"], kind="mergesort"
            ).reset_index(drop=True)

            substance_columns = [
                col for col in ["tobacco", "marihuana", "other_illicit_subs"] if col in patient_longitudinal.columns
            ]
            substance_use = patient_longitudinal.melt(
                id_vars=["patient_idx", "patientkey", "days_from_tpx"],
                value_vars=substance_columns,
                var_name="test",
                value_name="result",
            ).dropna(subset=["result"]).copy()
            substance_use["test"] = substance_use["test"].map(SUBSTANCE_USE_MAPPING).fillna(substance_use["test"])
            lowercase_results = substance_use["result"].astype(str).str.strip().str.lower()
            valid_substance = ~lowercase_results.isin(INVALID_STRINGS)
            substance_use = substance_use.loc[valid_substance].copy()
            normalized_results = lowercase_results.loc[valid_substance].map(
                {"yes": "Yes", "no": "No", "1": "Yes", "0": "No"}
            )
            substance_use["result"] = normalized_results.where(
                normalized_results.notna(), substance_use["result"].astype(str).str.strip()
            )
            self.tables["substance_use"] = substance_use.sort_values(
                ["patient_idx", "days_from_tpx"], kind="mergesort"
            ).reset_index(drop=True)
        else:
            self.tables["vital_signs"] = pd.DataFrame()
            self.tables["substance_use"] = pd.DataFrame()

        # Medications (interval table)
        all_medications = validate_dataframe(
            self._read_raw_table("MedicationTreatment").copy(), "medications", mapping_column="drug_category"
        )
        all_medications["drug_category"] = all_medications["drug_category"].astype(str)
        all_medications["start_date"] = to_safe_datetime(all_medications["medication_startdate"])
        all_medications["stop_date"] = to_safe_datetime(all_medications["medication_stopdate"])
        all_medications["duration_days"] = (all_medications["stop_date"] - all_medications["start_date"]).dt.days
        self._all_validated_medications = all_medications[["patientkey", "name", "drug_category", "duration_days"]].copy()

        cohort_medications = all_medications.merge(
            self._cohort_lookup[["patientkey", "patient_idx", "tpx_date"]],
            on="patientkey",
            how="inner",
        )
        if not cohort_medications.empty:
            cohort_medications = cohort_medications.dropna(subset=["start_date"]).copy()
            cohort_medications["start_day"] = (cohort_medications["start_date"] - cohort_medications["tpx_date"]).dt.days.astype("Int64")
            cohort_medications["stop_day"] = (cohort_medications["stop_date"] - cohort_medications["tpx_date"]).dt.days.astype("Int64")
            cohort_medications.loc[cohort_medications["stop_day"] < cohort_medications["start_day"], "stop_day"] = pd.NA
            cohort_medications = cohort_medications.sort_values(["patient_idx", "start_day"], kind="mergesort").reset_index(drop=True)
        self._cohort_base_medications = cohort_medications
        self.tables["medications"] = self.get_medications_for_train_keys(train_patient_keys=None)

        # Clinical event streams
        self.tables["cancer_events"] = self._attach_cohort(self._read_raw_table("AllCancerStatus"), date_column="date")
        self.tables["organ_events"] = self._attach_cohort(self._read_raw_table("OrganEvent"), date_column="organevent_date")
        self.tables["dialysis_events"] = self._attach_cohort(self._read_raw_table("Organ"), date_column="dialysis_date")
        self.tables["rejection_events"] = self._attach_cohort(
            self._read_raw_table("BiopsyRejection"), date_column="date", validation_key="rejection"
        )

        # Rejection treatments (date-matched via BiopsyRejection)
        biopsy_dates = self._read_raw_table("BiopsyRejection")[["biorejkey", "patientkey", "date"]].drop_duplicates(
            subset=["biorejkey", "patientkey"]
        )
        rejection_treatments = self._read_raw_table("RejectionTreatment").merge(
            biopsy_dates, on=["biorejkey", "patientkey"], how="inner"
        )
        rejection_treatments = self._attach_cohort(rejection_treatments, date_column="date")
        if not rejection_treatments.empty and "rjtreat" in rejection_treatments.columns:
            treatment_text = rejection_treatments["rjtreat"].astype(str).str.strip()
            valid_treatment = (
                rejection_treatments["rjtreat"].notna()
                & (~treatment_text.isin(REJECTION_TREATMENT_IGNORE))
                & (~treatment_text.str.lower().isin(INVALID_STRINGS))
            )
            rejection_treatments = rejection_treatments.loc[valid_treatment].copy()
            rejection_treatments["rjtreat"] = rejection_treatments["rjtreat"].astype(str).str.strip()
            rejection_treatments["rjtreat_group"] = (
                rejection_treatments["rjtreat"].map(REJECTION_TREATMENT_GROUPS).fillna("Other")
            )
            rejection_treatments = rejection_treatments.sort_values(
                ["patient_idx", "days_from_tpx"], kind="mergesort"
            ).reset_index(drop=True)
        self.tables["rejection_treatments"] = rejection_treatments

        # Graft loss (index graft only)
        graft_losses = self._read_raw_table("GraftLoss").merge(
            self._cohort_lookup[["patientkey", "patient_idx", "soaskey", "tpx_date"]],
            on=["patientkey", "soaskey"],
            how="inner",
        )
        if not graft_losses.empty:
            graft_losses["date"] = to_safe_datetime(graft_losses["date"], min_year=1900)
            graft_losses = graft_losses.dropna(subset=["date"])
            graft_losses["days_from_tpx"] = (graft_losses["date"] - graft_losses["tpx_date"]).dt.days.astype("int64")
            graft_losses = graft_losses.sort_values(["patient_idx", "days_from_tpx"], kind="mergesort")
            graft_loss_causes = self._read_raw_table("GraftLossCause")
            if not graft_loss_causes.empty:
                graft_losses = graft_losses.merge(
                    graft_loss_causes, on=["patientkey", "soaskey", "donorkey", "organkey"], how="left"
                )
            organ_names = self._read_raw_table("Organ")[["patientkey", "organkey", "organ"]]
            if not organ_names.empty:
                graft_losses = graft_losses.merge(organ_names, on=["patientkey", "organkey"], how="left")
            graft_losses = graft_losses.reset_index(drop=True)
        self.tables["graft_loss_events"] = graft_losses

        # Death events
        death_events = self._attach_cohort(self._read_raw_table("Stop"), date_column="date")
        if not death_events.empty:
            death_events = death_events[death_events["out"] == "Death"].copy()
            if not death_events.empty:
                death_causes = self._read_raw_table("DeathCause")
                if not death_causes.empty:
                    death_events = death_events.merge(
                        death_causes[["patientkey", "deathcause"]], on="patientkey", how="left"
                    )
            death_events = death_events.reset_index(drop=True)
        self.tables["death_events"] = death_events

        # Transplant events
        transplants = self._read_raw_table("Transplantation").merge(
            self._cohort_lookup[["patientkey", "patient_idx", "tpx_date"]],
            on="patientkey",
            how="inner",
        )
        if not transplants.empty:
            organ_dates = self._read_raw_table("Organ")[["patientkey", "soaskey", "tpxdate"]]
            transplants = transplants.merge(organ_dates, on=["patientkey", "soaskey"], how="left")
            transplants["tpx_event"] = transplants["tpxdate"]
            event_mapping = VALIDATION_REGISTRY["transplant_events"]["mapping"]
            event_columns = [col for col in event_mapping if col in transplants.columns]
            transplants["organ_type"] = transplants.get(
                "tpx", pd.Series("Unknown", index=transplants.index)
            ).fillna("Unknown")
            melted = transplants.melt(
                id_vars=["patient_idx", "patientkey", "soaskey", "organ_type", "tpx_date"],
                value_vars=event_columns,
                var_name="raw_event",
                value_name="date",
            ).dropna(subset=["date"])
            melted["type"] = melted["raw_event"].map(event_mapping)
            melted["date"] = to_safe_datetime(melted["date"])
            melted = melted.dropna(subset=["date"])
            melted["days_from_tpx"] = (melted["date"] - melted["tpx_date"]).dt.days.astype("int64")
            self.tables["transplant_events"] = melted.sort_values(
                ["patient_idx", "days_from_tpx"], kind="mergesort"
            ).reset_index(drop=True)
        else:
            self.tables["transplant_events"] = pd.DataFrame()

        # Patient diseases -> comorbidities and infection events
        diseases = self._read_raw_table("PatientDisease").merge(
            self._cohort_lookup[["patientkey", "patient_idx", "tpx_date"]],
            on="patientkey",
            how="inner",
        )
        if not diseases.empty:
            diseases["date"] = to_safe_datetime(diseases["date"])
            is_pre_transplant = diseases.get("is_pre", pd.Series(False, index=diseases.index)).fillna(False).astype(bool)
            diseases.loc[is_pre_transplant & diseases["date"].isna(), "date"] = diseases.loc[
                is_pre_transplant & diseases["date"].isna(), "tpx_date"
            ]
            diseases = diseases.dropna(subset=["date"]).copy()
            diseases["days_from_tpx"] = (diseases["date"] - diseases["tpx_date"]).dt.days.astype("int64")
            diseases = diseases.sort_values(["patient_idx", "days_from_tpx"], kind="mergesort")

            pathogen_table = self._read_raw_table("InfectionPathogen")
            site_table = self._read_raw_table("InfectionSite")
            if not pathogen_table.empty:
                diseases = diseases.merge(
                    pathogen_table, on=["diseasekey", "patientkey"], how="left", suffixes=("", "_path")
                )
            if not site_table.empty:
                diseases = diseases.merge(
                    site_table[["diseasekey", "patientkey", "infsite"]], on=["diseasekey", "patientkey"], how="left"
                )

            comorbidities = diseases[diseases["is_id"] == False].drop_duplicates(subset=["patientkey", "diseasekey"]).copy()
            if not comorbidities.empty:
                category_conditions = [
                    comorbidities["is_neoplasia"].fillna(False).astype(bool)
                    | comorbidities["is_skincancer"].fillna(False).astype(bool),
                    comorbidities["is_cp"].fillna(False).astype(bool),
                    comorbidities["is_mek"].fillna(False).astype(bool),
                    comorbidities["is_pretx"].fillna(False).astype(bool),
                    comorbidities["is_evdis"].fillna(False).astype(bool),
                ]
                category_labels = ["Malignancy", "Cardiovascular", "Metabolic/Kidney", "Prior transplant", "Events/Surgery"]
                comorbidities["category"] = np.select(category_conditions, category_labels, default="General")
                diagnosis_mapping = VALIDATION_REGISTRY["comorbidities"]["mapping"]
                comorbidities["patdiagnosis"] = comorbidities["patdiagnosis"].map(diagnosis_mapping).fillna("Other")
                comorbidities = comorbidities.sort_values(["patient_idx", "days_from_tpx"], kind="mergesort").reset_index(drop=True)
            self.tables["comorbidities"] = comorbidities

            infections = diseases[diseases["is_id"] == True].copy()
            if not infections.empty:
                infections["pathogen_species"] = infections["pathogen_species"].fillna("Unknown")
                infections["inftype"] = infections["inftype"].fillna("Unknown")
                infections["infsite"] = infections["infsite"].fillna("Unknown")
                infections["category"] = (
                    infections["patdiagnosis"]
                    .map(INFECTION_REGISTRY["patdiagnosis_to_category"])
                    .fillna(infections["pathogen_species"].map(INFECTION_REGISTRY["pathogen_to_category"]))
                    .fillna("Unknown")
                )
                category_series = infections["category"]
                type_series = infections["inftype"]
                infections["clinically_significant"] = (
                    ((category_series == "Bacteria") & (type_series == "Proven disease"))
                    | ((category_series == "Virus") & type_series.isin(["Proven disease", "Probable disease", "Viral syndrome"]))
                    | ((category_series == "Fungi") & type_series.isin(["Proven disease", "Probable disease"]))
                )
                infections = infections.sort_values(["patient_idx", "days_from_tpx"], kind="mergesort").reset_index(drop=True)
            self.tables["infection_events"] = infections
        else:
            self.tables["comorbidities"] = pd.DataFrame()
            self.tables["infection_events"] = pd.DataFrame()

        # Immunology (missing dates default to transplant date)
        self.tables["immu_hla"] = self._attach_cohort(
            self._read_raw_table("ImmunologyAntiHLA"), date_column="date", fill_missing_date=True
        )
        self.tables["immu_cm"] = self._attach_cohort(
            self._read_raw_table("ImmunologyCM"), date_column="date", fill_missing_date=True
        )
        self.tables["immu_dsa"] = self._attach_cohort(
            self._read_raw_table("ImmunologyDSA"), date_column="date", fill_missing_date=True
        )

    def _build_static_groups(self) -> None:
        """Precompute static baseline dictionaries once for every cohort patient."""
        donor_records = {
            row["donorkey"]: row
            for row in self._read_raw_table("Donor").drop_duplicates(subset=["donorkey"]).to_dict("records")
        }

        donor_serology_table = self._read_raw_table("DonorSerology")
        donor_serology_by_key: Dict[Any, Dict[str, int]] = {}
        if not donor_serology_table.empty:
            serology_mapping = VALIDATION_REGISTRY["serology"]["mapping"]
            cohort_donor_keys = set(self.cohort_table["donorkey"].dropna())
            donor_serology = donor_serology_table[donor_serology_table["donorkey"].isin(cohort_donor_keys)].copy()
            donor_serology["label"] = donor_serology["test"].map(serology_mapping).fillna(donor_serology["test"])
            donor_serology["numeric_result"] = donor_serology["result"].apply(pos_to_int)
            for donor_key, group in donor_serology.groupby("donorkey"):
                donor_serology_by_key[donor_key] = dict(zip(group["label"], group["numeric_result"]))

        patient_serology_table = self.tables["patient_serology"]
        patient_serology_by_index: Dict[int, Dict[str, Any]] = {}
        if not patient_serology_table.empty:
            pre_transplant_serology = patient_serology_table[patient_serology_table["days_from_tpx"] <= 0]
            if not pre_transplant_serology.empty:
                latest_serology = (
                    pre_transplant_serology.sort_values("days_from_tpx", kind="mergesort")
                    .groupby(["patient_idx", "test"], sort=False)["result"]
                    .last()
                )
                for (patient_index, test_name), value in latest_serology.items():
                    patient_serology_by_index.setdefault(int(patient_index), {})[test_name] = value

        raw_organ_events = self._read_raw_table("OrganEvent")
        etiology_by_patient: Dict[Any, Any] = {}
        if not raw_organ_events.empty and "organevent_category" in raw_organ_events.columns:
            underlying = raw_organ_events[
                (raw_organ_events["organevent_category"] == "Underlyingdisease")
                & (raw_organ_events["patientkey"].isin(self.patient_to_index))
            ]
            for patient_key, group in underlying.groupby("patientkey", sort=False):
                etiology_by_patient[patient_key] = group.iloc[0]["organevent"]

        transplant_fields = [
            "tpx_year", "abocomp", "urgentlisting", "virtual_based_tpx",
            "pre_tpxspecific_count", "organ_resec", "coldisch_kidney1",
            "coldisch_kidney2", "asystolic_isch", "urine24", "dialysistype",
            "dialysistype_tx", "dgf", "dgf_duration", "ec_transfusion",
            "nephrectomy", "past_pregnancy", "procedure_provider",
            "listingtpx", "organ_count", "tpx_resec", "tpx_order",
        ]
        patient_fields = ["tpx_age", "sex", "ethnicity", "bg", "pre_organ_count", "pre_tpx_count", "istreat"]
        donor_demo_fields = ["donage", "sex", "donheight", "bg", "doncod", "dontype"]
        donor_medical_fields = ["donsmokh", "donmc", "graftcad", "graftvalvdis", "donef"]
        donor_social_fields = ["donrelsubtype", "altruistic", "kpd", "identical_twins"]
        hla_fields = [
            "hlaamismatch", "hlabmismatch", "hlacmismatch", "hladqbmismatch",
            "hladpbmismatch", "hladrb1mismatch", "hladrb35mismatch", "sumhlamismatch",
        ]

        groups: Dict[str, List[Dict[str, Any]]] = {
            "transplant_info": [],
            "patient_demographics": [],
            "donor_demographics": [],
            "donor_medical": [],
            "donor_social": [],
            "etiology": [],
            "hla_mismatch": [],
            "serology_mismatch": [],
        }

        for patient_index, record in enumerate(self.cohort_table.to_dict("records")):
            transplant_info = _extract_static_fields(record, transplant_fields, "static_transplant")
            delayed_graft = transplant_info.get("Delayed graft function")
            urine_24h = transplant_info.get("24h Urine Collection")
            transplant_info["Graft recovery score"] = (
                int(delayed_graft * 2 + urine_24h) if pd.notna(delayed_graft) and pd.notna(urine_24h) else 4
            )
            groups["transplant_info"].append(transplant_info)
            groups["patient_demographics"].append(_extract_static_fields(record, patient_fields, "static_patient"))

            donor_record = donor_records.get(record.get("donorkey"), {})
            groups["donor_demographics"].append(_extract_static_fields(donor_record, donor_demo_fields, "static_donor"))
            groups["donor_medical"].append(_extract_static_fields(donor_record, donor_medical_fields, "static_donor"))
            groups["donor_social"].append(_extract_static_fields(donor_record, donor_social_fields, "static_donor"))

            patient_key = record["patientkey"]
            groups["etiology"].append({"Etiology": etiology_by_patient[patient_key]} if patient_key in etiology_by_patient else {})

            hla_mismatch = _extract_static_fields(record, hla_fields, "static_mismatch")
            hla_mismatch["Mismatch HLA sum (minimum)"] = sum(
                value for key, value in hla_mismatch.items() if "sum" not in key.lower()
            )
            groups["hla_mismatch"].append(hla_mismatch)

            patient_sero = patient_serology_by_index.get(patient_index, {})
            donor_sero = donor_serology_by_key.get(record.get("donorkey"), {})
            if patient_sero:
                mismatches = {}
                for code, label in SEROLOGY_MAPPING.items():
                    donor_symbol = test_to_symbol(donor_sero.get(label))
                    recipient_symbol = test_to_symbol(patient_sero.get(label))
                    if donor_symbol != "?" and recipient_symbol != "?":
                        mismatches[code] = f"D{donor_symbol}/R{recipient_symbol}"
                serology_mismatch = _extract_static_fields(mismatches, list(mismatches.keys()), "static_mismatch")
            else:
                serology_mismatch = {}
            groups["serology_mismatch"].append(serology_mismatch)

        self.static_groups = groups

    def build_split_cohort_metadata(
        self,
        split_map: Dict[str, str],
        strategy: str,
        limit_date: Optional[pd.Timestamp],
        follow_up_list,
        min_test_samples: int,
    ) -> Tuple[pd.DataFrame, np.ndarray, List[int], Optional[Dict[int, int]]]:
        """Build per-patient cohort metadata, temporal cutoffs, and valid eval follow-ups (shared by teav & classic_ml)."""
        patient_keys = self.cohort_table["patientkey"].astype(str).tolist()
        splits = np.array([split_map.get(key, "") for key in patient_keys], dtype=object)
        transplant_dates = pd.to_datetime(self.cohort_table["tpx_date"])
        censor_days = self.censor_days_teav.astype(np.int64)
        max_follow_up = censor_days - 1
        days_to_limit = np.full(self.patient_count, NO_LIMIT_SENTINEL, dtype=np.int64)
        strict_upper_bounds: Optional[Dict[int, int]] = None

        if strategy == "temporal" and limit_date is not None:
            days_until_wall = (pd.to_datetime(limit_date) - transplant_dates).dt.days.to_numpy(dtype=np.int64)
            is_train_or_val = np.isin(splits, ["train", "validation"])
            days_to_limit = np.where(is_train_or_val, days_until_wall, NO_LIMIT_SENTINEL)
            max_follow_up = np.where(is_train_or_val, np.minimum(max_follow_up, days_until_wall), max_follow_up)
            strict_upper_bounds = {
                index: int(days_until_wall[index]) for index in range(self.patient_count) if is_train_or_val[index]
            }

        sorted_follow_ups = sorted(int(day) for day in follow_up_list if day is not None)
        test_censor_days = censor_days[splits == "test"]
        eval_follow_ups = [day for day in sorted_follow_ups if int((test_censor_days > day).sum()) >= min_test_samples]

        cohort_metadata = pd.DataFrame({
            "patient_idx": np.arange(self.patient_count, dtype=np.int64),
            "patientkey": patient_keys,
            "patid": self.cohort_table["patid"].astype(str).tolist(),
            "split_group": splits.astype(str),
            "tpx_date": transplant_dates.dt.strftime("%Y-%m-%d").tolist(),
            "censor_day": censor_days,
            "death_day": self.death_days.astype(np.int64),
            "graft_loss_day": self.graft_loss_days.astype(np.int64),
            "yob": self.birth_years.astype(np.float64),
            "tpx_year": self.transplant_years.astype(np.float64),
            "hosp_start_day": self.hospital_start_days.astype(np.float64),
            "hosp_stop_day": self.hospital_stop_days.astype(np.float64),
            "max_allowed_fup": max_follow_up.astype(np.int64),
            "days_to_limit": days_to_limit.astype(np.int64),
        })
        return cohort_metadata, splits, eval_follow_ups, strict_upper_bounds

    def export_fastehr_sqlite(self, db_path: str | Path) -> Path:
        """Write a FastEHR-compatible SQLite database (static, diagnosis, measurement_* tables)."""
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        if db_path.exists():
            db_path.unlink()

        self.db_path = str(db_path)
        database_connection = sqlite3.connect(self.db_path)
        database_cursor = database_connection.cursor()

        centers = sorted(self.cohort_table["procedure_provider"].fillna("UNKNOWN").astype(str).unique())
        center_to_practice_id = {center: index + 1 for index, center in enumerate(centers)}
        self.center_to_practice_id = center_to_practice_id

        database_cursor.execute("""
            CREATE TABLE static_table (
                PRACTICE_ID integer, PATIENT_ID integer, ETHNICITY text, YEAR_OF_BIRTH text,
                SEX text, COUNTRY text, IMD integer, HEALTH_AUTH text,
                INDEX_DATE text, START_DATE text, END_DATE text
            )
        """)
        static_rows = []
        for patient_index, row in self.cohort_table.iterrows():
            center = str(row["procedure_provider"]) if pd.notna(row["procedure_provider"]) else "UNKNOWN"
            practice_id = center_to_practice_id[center]
            birth_year = int(row["yob"]) if pd.notna(row["yob"]) else 1970
            transplant_date_str = row["tpx_date"].strftime("%Y-%m-%d")
            end_date_str = row["censor_date_teav"].strftime("%Y-%m-%d")
            ethnicity = str(row["ethnicity"]) if pd.notna(row["ethnicity"]) else "Unknown"
            sex = str(row["sex"]) if pd.notna(row["sex"]) else "Unknown"
            static_rows.append((
                practice_id, int(patient_index), ethnicity, f"{birth_year:04d}-01-01",
                sex, "CH", 0, center, transplant_date_str, transplant_date_str, end_date_str,
            ))
        database_cursor.executemany("INSERT INTO static_table VALUES (?,?,?,?,?,?,?,?,?,?,?)", static_rows)
        database_cursor.execute(
            "CREATE INDEX static_index ON static_table (PRACTICE_ID, PATIENT_ID, HEALTH_AUTH, COUNTRY, SEX, ETHNICITY)"
        )

        database_cursor.execute(
            "CREATE TABLE patient_id_map (PATIENT_ID integer, patientkey text, patid text, PRACTICE_ID integer)"
        )
        database_cursor.executemany(
            "INSERT INTO patient_id_map VALUES (?,?,?,?)",
            [
                (
                    int(patient_index),
                    str(row["patientkey"]),
                    str(row["patid"]),
                    center_to_practice_id[str(row["procedure_provider"]) if pd.notna(row["procedure_provider"]) else "UNKNOWN"],
                )
                for patient_index, row in self.cohort_table.iterrows()
            ],
        )

        patient_practice_ids = np.array(
            [center_to_practice_id[str(center) if pd.notna(center) else "UNKNOWN"] for center in self.cohort_table["procedure_provider"]],
            dtype=np.int64,
        )
        patient_transplant_dates = self.cohort_table["tpx_date"].to_list()

        def _format_event_date(patient_index: int, relative_day: int) -> str:
            return (patient_transplant_dates[patient_index] + pd.Timedelta(days=int(relative_day))).strftime("%Y-%m-%d")

        database_cursor.execute(
            "CREATE TABLE diagnosis_table (PRACTICE_ID integer, PATIENT_ID integer, EVENT text, DATE text)"
        )
        diagnosis_rows: List[Tuple[int, int, str, str]] = []

        def _append_diagnoses(table_name: str, day_column: str, formatter) -> None:
            table = self.tables.get(table_name)
            if table is None or table.empty:
                return
            for row in table.itertuples(index=False):
                event_label = formatter(row)
                if event_label is not None:
                    patient_index = int(row.patient_idx)
                    day_value = getattr(row, day_column)
                    if pd.notna(day_value):
                        diagnosis_rows.append((
                            int(patient_practice_ids[patient_index]),
                            patient_index,
                            event_label,
                            _format_event_date(patient_index, int(day_value)),
                        ))

        _append_diagnoses("infection_events", "days_from_tpx", lambda row: f"INF_{row.category}_{'SIG' if row.clinically_significant else 'ALL'}")
        _append_diagnoses("comorbidities", "days_from_tpx", lambda row: f"COMORB_{_sanitize_sql_identifier(row.patdiagnosis)}")
        _append_diagnoses("rejection_events", "days_from_tpx", lambda row: f"REJ_{_sanitize_sql_identifier(row.rj)}" if hasattr(row, "rj") and pd.notna(row.rj) else None)
        _append_diagnoses("rejection_treatments", "days_from_tpx", lambda row: f"REJ_TREAT_{_sanitize_sql_identifier(row.rjtreat)}" if pd.notna(row.rjtreat) else None)
        _append_diagnoses("substance_use", "days_from_tpx", lambda row: f"SUBUSE_{_sanitize_sql_identifier(row.test)}_{_sanitize_sql_identifier(row.result)}" if pd.notna(row.result) else None)
        _append_diagnoses("organ_events", "days_from_tpx", lambda row: f"ORGEV_{_sanitize_sql_identifier(row.organevent)}" if hasattr(row, "organevent") and pd.notna(row.organevent) else None)
        _append_diagnoses("medications", "start_day", lambda row: f"MED_START_{_sanitize_sql_identifier(row.name)}" if pd.notna(row.name) else None)
        _append_diagnoses("graft_loss_events", "days_from_tpx", lambda _row: "GRAFT_LOSS")
        _append_diagnoses("death_events", "days_from_tpx", lambda _row: "DEATH")

        database_cursor.executemany("INSERT INTO diagnosis_table VALUES (?,?,?,?)", diagnosis_rows)
        database_cursor.execute("CREATE INDEX diagnosis_index ON diagnosis_table (PRACTICE_ID)")

        created_tables = set()
        for source_name in ("patient_labs", "organ_labs", "patient_indexes", "vital_signs"):
            source_table = self.tables.get(source_name)
            if source_table is None or source_table.empty:
                continue
            numeric_subset = source_table.assign(
                numeric_value=pd.to_numeric(source_table["result"], errors="coerce")
            ).dropna(subset=["numeric_value"])
            for test_name, group in numeric_subset.groupby("test"):
                measurement_name = _sanitize_sql_identifier(test_name)
                table_name = f"measurement_{measurement_name}"
                if table_name not in created_tables:
                    database_cursor.execute(
                        f"CREATE TABLE {table_name} (PRACTICE_ID int, PATIENT_ID int, EVENT text, VALUE real, DATE text)"
                    )
                    database_cursor.execute(f"CREATE INDEX '{measurement_name}_PRACTICE_ID_idx' ON {table_name} (PRACTICE_ID)")
                    created_tables.add(table_name)
                measurement_rows = [
                    (
                        int(patient_practice_ids[int(patient_index)]),
                        int(patient_index),
                        measurement_name,
                        float(value),
                        _format_event_date(int(patient_index), int(day)),
                    )
                    for patient_index, day, value in zip(
                        group["patient_idx"], group["days_from_tpx"], group["numeric_value"]
                    )
                ]
                database_cursor.executemany(f"INSERT INTO {table_name} VALUES (?,?,?,?,?)", measurement_rows)

        database_connection.commit()
        database_connection.close()
        logging.info(f"Exported FastEHR SQLite DB to {db_path} ({len(created_tables)} measurement tables)")
        return db_path

    def assign_splits(
        self,
        ratios: List[float] = SPLIT_RATIOS,
        seed: int = SPLIT_RANDOM_SEED,
        strategy: str = "random",
        test_center: str = SPLIT_TEST_CENTER,
        save_dir: Optional[str | Path] = None,
        load_dir: Optional[str | Path] = None,
    ) -> Tuple[Dict[str, str], Optional[pd.Timestamp]]:
        """Assign canonical train/validation/test splits and return ``(split_map, limit_date)``."""
        ratio_tag = "-".join(f"{int(100 * ratio):02d}" for ratio in ratios)
        filename = (
            f"splits_strat-{strategy}-{test_center}_seed-{seed}_ratios-{ratio_tag}.csv"
            if strategy == "center"
            else f"splits_strat-{strategy}_seed-{seed}_ratios-{ratio_tag}.csv"
        )

        limit_date = None
        if load_dir is not None:
            load_path = Path(load_dir) / filename
            if not load_path.exists():
                raise FileNotFoundError(f"Expected split file not found: {load_path}")
            split_table = pd.read_csv(load_path)
            self.cohort_table["split_group"] = self.cohort_table["patientkey"].map(
                split_table.set_index("patientkey")["split_group"]
            )
            if strategy == "temporal":
                limit_date = self.cohort_table.loc[self.cohort_table["split_group"] == "test", "tpx_date"].min()
        else:
            generator = np.random.default_rng(seed)
            if strategy == "random":
                shuffled = generator.permutation(self.cohort_table["patientkey"].unique())
                train_count = int(len(shuffled) * ratios[0])
                val_count = int(len(shuffled) * ratios[1])
                val_set = set(shuffled[train_count : train_count + val_count])
                test_set = set(shuffled[train_count + val_count :])
            elif strategy == "center":
                is_test_center = self.cohort_table["procedure_provider"] == test_center
                test_set = set(self.cohort_table.loc[is_test_center, "patientkey"].unique())
                non_test = generator.permutation(self.cohort_table.loc[~is_test_center, "patientkey"].unique())
                train_count = int(len(non_test) * (ratios[0] / (ratios[0] + ratios[1])))
                val_set = set(non_test[train_count:])
            elif strategy == "temporal":
                chronological = self.cohort_table.sort_values("tpx_date")
                ordered_patients = chronological["patientkey"].unique()
                test_count = int(len(ordered_patients) * ratios[2])
                test_set = set(ordered_patients[-test_count:])
                limit_date = chronological.loc[chronological["patientkey"] == ordered_patients[-test_count], "tpx_date"].iloc[0]
                non_test = generator.permutation(ordered_patients[:-test_count])
                train_count = int(len(non_test) * (ratios[0] / (ratios[0] + ratios[1])))
                val_set = set(non_test[train_count:])
            else:
                raise ValueError(f"Unknown split strategy: {strategy}")

            self.cohort_table["split_group"] = self.cohort_table["patientkey"].map(
                lambda key: "test" if key in test_set else ("validation" if key in val_set else "train")
            )

        self.split_limit_date = limit_date if strategy == "temporal" else None

        if save_dir is not None:
            save_path = Path(save_dir) / filename
            save_path.parent.mkdir(parents=True, exist_ok=True)
            self.cohort_table[["patientkey", "split_group"]].drop_duplicates().to_csv(save_path, index=False)

        split_map = {
            str(patient_key): split_name
            for patient_key, split_name in zip(self.cohort_table["patientkey"], self.cohort_table["split_group"])
        }
        return split_map, self.split_limit_date
