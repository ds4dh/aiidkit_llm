"""
Optional Native FastEHR & BEHRT Export Bridge (``v4.0/fastehr``).

Exports the STCS SQLite database into FastEHR's hive-partitioned ``PolarsDataset``
and PyTorch Lightning ``FoundationalDataModule`` (with train-split-only TDigest
``meta_information.pickle`` so validation/test statistics never leak), plus an
optional BEHRT Parquet export via ``FastEHR.adapters.BEHRT.BehrtDFBuilder``.
"""

from __future__ import annotations

import logging
import pickle
import shutil
import sqlite3
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from FastEHR.adapters.BEHRT import BehrtDFBuilder
from FastEHR.dataloader import FoundationalDataModule
from tdigest import TDigest

from src.core.store import STCSStore


def compute_train_only_meta_information(
    db_path: str | Path,
    train_practice_ids: List[int],
) -> dict:
    """Compute FastEHR ``meta_information`` strictly restricted to ``train_practice_ids``."""
    database_connection = sqlite3.connect(str(db_path))
    database_cursor = database_connection.cursor()
    practice_id_csv = ",".join(str(int(practice_id)) for practice_id in train_practice_ids)
    train_filter = f"WHERE PRACTICE_ID IN ({practice_id_csv})"

    metadata = {}

    static_metadata = {}
    for column in ("SEX", "IMD", "ETHNICITY"):
        database_cursor.execute(f"SELECT DISTINCT {column} FROM static_table")
        all_categories = [row[0] for row in database_cursor.fetchall()]
        database_cursor.execute(f"SELECT {column}, COUNT(*) FROM static_table {train_filter} GROUP BY {column}")
        train_counts = dict(database_cursor.fetchall())
        static_metadata[column] = pd.DataFrame({
            "category": all_categories,
            "count": [int(train_counts.get(category, 0)) for category in all_categories],
        })
    metadata["static_table"] = static_metadata

    database_cursor.execute(f"SELECT EVENT, COUNT(*) FROM diagnosis_table {train_filter} GROUP BY EVENT")
    diagnosis_rows = database_cursor.fetchall()
    if diagnosis_rows:
        events, counts = zip(*diagnosis_rows)
        metadata["diagnosis_table"] = pd.DataFrame({"event": list(events), "count": [int(count) for count in counts]})
    else:
        metadata["diagnosis_table"] = pd.DataFrame({"event": [], "count": []})

    database_cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'measurement_%'")
    measurement_tables = sorted(row[0] for row in database_cursor.fetchall())

    measurements, total_counts, observed_counts = [], [], []
    digests, minimums, maximums, means = [], [], [], []
    lower_cutoffs, upper_cutoffs = [], []

    for table_name in measurement_tables:
        measurement_name = table_name[len("measurement_") :]
        database_cursor.execute(f"SELECT COUNT(*), COUNT(VALUE) FROM {table_name} {train_filter}")
        total_count, observed_count = database_cursor.fetchone()
        if observed_count and observed_count > 0:
            digest = TDigest()
            database_cursor.execute(f"SELECT VALUE FROM {table_name} {train_filter} AND VALUE IS NOT NULL")
            values = np.array([row[0] for row in database_cursor.fetchall()], dtype=np.float64)
            if len(values) > 0:
                digest.batch_update(values)
                interquartile_range = digest.percentile(75) - digest.percentile(25)
                lower_cutoff = float(digest.percentile(25) - 1.5 * interquartile_range)
                upper_cutoff = float(digest.percentile(75) + 1.5 * interquartile_range)
                min_value, max_value, mean_value = float(values.min()), float(values.max()), float(values.mean())
            else:
                digest = lower_cutoff = upper_cutoff = min_value = max_value = mean_value = None
        else:
            digest = lower_cutoff = upper_cutoff = min_value = max_value = mean_value = None

        measurements.append(measurement_name)
        total_counts.append(int(total_count or 0))
        observed_counts.append(int(observed_count or 0))
        digests.append(digest)
        minimums.append(min_value)
        maximums.append(max_value)
        means.append(mean_value)
        lower_cutoffs.append(lower_cutoff)
        upper_cutoffs.append(upper_cutoff)

    metadata["measurement_tables"] = pd.DataFrame({
        "event": measurements,
        "count": total_counts,
        "count_obs": observed_counts,
        "digest": digests,
        "min": minimums,
        "max": maximums,
        "mean": means,
        "approx_lqr": lower_cutoffs,
        "approx_uqr": upper_cutoffs,
    })

    database_connection.close()
    return metadata


def build_fastehr_polars_dataset(
    store: STCSStore,
    output_dir: str | Path,
    test_center: str = "CHUV",
    num_threads: int = 4,
    batch_size: int = 64,
    min_workers: int = 0,
    adapter: Optional[str] = None,
    global_diagnoses: bool = True,
    train_only_meta: bool = True,
    export_behrt: bool = False,
) -> FoundationalDataModule:
    """Build a native FastEHR SQLite DB, hive-partitioned PolarsDataset, and FoundationalDataModule."""
    output_dir = Path(output_dir)
    db_path = output_dir / "stcs_fastehr.db"
    dataset_dir = output_dir / "fastehr_dataset"

    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    for split_name in ("train", "val", "test"):
        (dataset_dir / f"split={split_name}").mkdir(parents=True, exist_ok=True)

    store.export_fastehr_sqlite(db_path)

    center_map = store.center_to_practice_id
    all_practice_ids = sorted(center_map.values())
    test_practice_id = center_map.get(test_center)
    if test_practice_id is not None and len(all_practice_ids) >= 3:
        remaining = [pid for pid in all_practice_ids if pid != test_practice_id]
        practice_splits = {"test": [test_practice_id], "val": [remaining[-1]], "train": remaining[:-1]}
    else:
        practice_splits = {
            "train": all_practice_ids[:-2] if len(all_practice_ids) > 2 else all_practice_ids,
            "val": all_practice_ids[-2:-1] if len(all_practice_ids) > 2 else [],
            "test": all_practice_ids[-1:] if len(all_practice_ids) > 1 else [],
        }

    splits_pickle = output_dir / "practice_id_splits.pickle"
    with open(splits_pickle, "wb") as handle:
        pickle.dump(practice_splits, handle, protocol=pickle.HIGHEST_PROTOCOL)

    meta_pickle: Optional[Path] = None
    if train_only_meta and practice_splits["train"]:
        meta_info = compute_train_only_meta_information(db_path, practice_splits["train"])
        meta_pickle = dataset_dir / "meta_information.pickle"
        with open(meta_pickle, "wb") as handle:
            pickle.dump(meta_info, handle, protocol=pickle.HIGHEST_PROTOCOL)
        logging.info(f"Saved train-only FastEHR meta_information to {meta_pickle}")

    data_module = FoundationalDataModule(
        path_to_db=str(db_path),
        path_to_ds=str(dataset_dir) + "/",
        load=False,
        include_diagnoses=True,
        include_measurements=True,
        drop_missing_data=False,
        drop_empty_dynamic=True,
        tokenizer="tabular",
        overwrite_practice_ids=str(splits_pickle),
        overwrite_meta_information=str(meta_pickle) if meta_pickle is not None else None,
        num_threads=num_threads,
        batch_size=batch_size,
        min_workers=min_workers,
        adapter=adapter,
        global_diagnoses=global_diagnoses,
    )

    if export_behrt:
        export_behrt_parquet(
            db_path=db_path,
            dataset_dir=dataset_dir,
            output_dir=output_dir / "behrt_parquet",
            batch_size=batch_size,
        )

    return data_module


def export_behrt_parquet(
    db_path: str | Path,
    dataset_dir: str | Path,
    output_dir: str | Path,
    batch_size: int = 64,
) -> Path:
    """Export FastEHR dataset to BEHRT-compatible Parquet files (train/val/test)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    behrt_module = FoundationalDataModule(
        path_to_db=str(db_path),
        path_to_ds=str(dataset_dir).rstrip("/") + "/",
        load=True,
        tokenizer="tabular",
        batch_size=batch_size,
        min_workers=0,
        adapter="BEHRT",
    )
    token_map = behrt_module.adapter.converter.tokenizer
    for split_name, dataloader in (
        ("train", behrt_module.train_dataloader()),
        ("val", behrt_module.val_dataloader()),
        ("test", behrt_module.test_dataloader()),
    ):
        builder = BehrtDFBuilder(token_map=token_map, min_seq_len=1)
        for batch in dataloader:
            builder.add_batch(batch["tokens"], batch["ages"])
        builder.flush().to_parquet(output_dir / f"{split_name}.parquet", index=False)
    return output_dir
