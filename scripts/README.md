# Modeling & Evaluation (`src/` + `scripts/` + `configs/`)

Pre-training, multi-task fine-tuning, Classic ML baselines (`LR`, `RF`, `XGB`), and 5-run statistical comparison for `t-EAV-Transformer`.

## 1. What to Put Where

Set `data_dir` in the YAML configs under `configs/` to your `v4.0` processed stores:
- Transformer (`configs/discriminative_training_compact.yaml`): `<data_root>/processed/v4.0/teav`
- Classic ML (`configs/discriminative_classic_ml.yaml`): `<data_root>/processed/v4.0/classic_ml`

Training outputs and comparison reports are written under `results/` (ignored by git).

## 2. Install

From the repository root:

```bash
uv sync
```

## 3. Usage

### `t-EAV-Transformer` (Compact `8L × 384d`)

```bash
# 1. Masked Language Modeling pre-training
.venv/bin/python scripts/train_mlm.py \
  -c configs/discriminative_training_compact.yaml \
  -o '{"data_split_type":"temporal_split"}'

# 2. Multi-task fine-tuning (11 acute infection tasks @ 30/60/90d)
.venv/bin/python scripts/train_classification.py \
  -c configs/discriminative_training_compact.yaml \
  --tasks multitask_infections \
  -o '{"data_split_type":"temporal_split"}'
```

### Classic ML Baselines (`LR`, `RF`, `XGB`)

```bash
# Optuna hyperparameter search (50 trials)
.venv/bin/python scripts/train_classic_ml.py \
  -c configs/discriminative_classic_ml.yaml \
  --tasks infection_bacteria \
  --models logistic_regression random_forest xgboost \
  -o '{"data_split_type":"temporal_split"}'

# 5-seed multi-run evaluation reusing tuned best_params.json
.venv/bin/python scripts/train_classic_ml.py \
  -c configs/discriminative_classic_ml.yaml \
  --tasks infection_bacteria \
  --reuse-best-params \
  --seeds 1234 1235 1236 1237 1238 \
  -o '{"data_split_type":"temporal_split"}'
```

### Head-to-Head Comparison (5-Run 95% t-CIs & Paired t-Tests)

```bash
.venv/bin/python scripts/analysis_comparison.py \
  --splits random_split temporal_split center_split \
  --tasks infection_bacteria \
  --proposed-model teav_tf \
  --contender-models logistic_regression random_forest xgboost \
  --seeds 1234 1235 1236 1237 1238
```

### HPC Slurm Launchers

- `scripts/submit_teav_tf_full_pipeline.sh` — Full Optuna PT/FT + 5-seed Classic ML + 5-seed `t-EAV-TF` + comparison DAG
- `scripts/submit_teav_tf_per_category.sh` — Per-category multi-task ablation (`Bacteria` / `Virus` / `Fungi`)
- `scripts/submit_classic_ml_no_recency.sh` — Classic ML feature-exclusion + 5-run comparison DAG
- `scripts/submit_teav_v2_ablation_temporal.sh` — Incremental architecture ablation (`V0 → V3`)
