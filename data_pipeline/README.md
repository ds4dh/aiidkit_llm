# Data Pipeline (`data_pipeline/`)

Builds compact, single-copy STCS `v4.0` datasets (`teav/`, `classic_ml/`, `longitudinal/`, and optional `fastehr/`) from raw clinical Parquet tables.

## 1. What to Put Where

Point `STCS_DATA_DIR` (or `--input-dir`) to the directory containing the raw STCS `parquet/` tables (default: `/home/shares/ds4dh/aiidkit_project/data_new/parquet`).

Outputs are written to `<output-dir>/`:
```text
v4.0/
├── splits/          # Patient-level train/val/test CSVs (random, temporal, center)
├── teav/            # Pre-tokenized dynamic t-EAV stores (manifest.json + sequences.npz + labels.npz)
└── classic_ml/      # Vectorized tabular index stores (manifest.json + indexes.npz)
```

## 2. Install

Uses an isolated Python 3.11 environment (required for `polars==0.17.12` / `FastEHR`):

```bash
cd data_pipeline
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python \
  "polars==0.17.12" "numpy>=1.22.3,<2" "pandas>=2.0,<2.3" \
  "pyarrow>=14,<18" "scikit-learn>=1.3.2" "scipy" "tqdm" "tdigest>=0.5.2.2"
uv pip install --python .venv/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  "torch" "pytorch-lightning>=1.9.3"
uv pip install --python .venv/bin/python --no-deps -e ./FastEHR
```

## 3. Usage

```bash
# Build teav and classic_ml for all 3 split strategies (random, temporal, center)
.venv/bin/python scripts/run_pipeline.py \
  --input-dir /path/to/parquet \
  --output-dir /path/to/processed/v4.0 \
  --targets teav classic_ml \
  --strategies random temporal center

# Reuse existing split CSVs without regenerating splits
.venv/bin/python scripts/run_pipeline.py \
  --output-dir /path/to/processed/v4.0 \
  --load-splits-dir /path/to/processed/v4.0/splits \
  --targets teav classic_ml \
  --strategies temporal center

# Run leakage & cross-model label alignment audit
.venv/bin/python scripts/audit_leakage.py --processed-dir /path/to/processed/v4.0
```

Feature selection and aggregation windows are configured in `src/core/constants.py` (`CLASSIC_ML_FEATURE_CONFIG`).
