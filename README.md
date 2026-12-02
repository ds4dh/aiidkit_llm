# AIIDKIT

End-to-end clinical risk modeling suite for longitudinal electronic health records, combining sequence-based deep learning models, tabular machine learning baselines, data preprocessing, and a Dockerized clinical decision-support web tool.

## Sub-packages

| Sub-package | Purpose | Directory |
| :--- | :--- | :--- |
| Data pipeline | Preprocessing raw clinical tables into portable sequence and tabular stores | [data_pipeline/](data_pipeline/) |
| Web tool | Dockerized clinical decision-support interface using a pre-exported model and embeddings bundle | [web_tool/](web_tool/) |

## Repository layout

```text
aiidkit/
├── data_pipeline/       # Preprocessing pipeline (isolated Python environment)
├── src/                 # Core model architectures, dynamic dataset loaders, and evaluation utilities
├── scripts/             # Training, HPO, statistical comparison, interpretability, and Slurm launchers
├── configs/             # YAML configurations for sequence and tabular models
├── web_tool/            # Flask UI, bundle exporter, and static assets
├── Dockerfile           # Production container image for web_tool
└── docker-compose.yml   # Local and server deployment for web_tool
```

---

## Modeling and evaluation

All training and evaluation scripts share the same core CLI flags:
- `-c / --config`: path to the YAML config
- `--split`: data split strategy (`random_split`, `temporal_split`, or `center_split`)
- `--tasks`: outcome task(s) to train or evaluate
- `--n-repeats N`: number of repeated training runs (`1` = single run with bootstrap confidence intervals; `> 1`, e.g. `5`, runs `N` seeds for multi-run 95% t-confidence intervals and paired t-tests)

### 1. Setup and data placement

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/ds4dh/aiidkit_llm.git aiidkit
cd aiidkit
uv sync
```

Set `data_dir` in the YAML files under `configs/` to your preprocessed sequence and tabular data directories. Model checkpoints, predictions, and analysis outputs are written under `results/` (git-ignored).

### 2. Training sequence models

The YAML configs include default hyperparameters previously selected via Optuna, so you can run pre-training and fine-tuning directly. When `--n-repeats > 1` is passed, the script runs all repeats and automatically links the highest validation-set checkpoint for downstream single-model analyses and web deployment:

```bash
# 1. Self-supervised pre-training
.venv/bin/python scripts/train_mlm.py \
  -c configs/discriminative_training_compact.yaml \
  --split temporal_split

# 2. Multi-task fine-tuning (pass --n-repeats 5 for multi-run CIs, or omit for a single run)
.venv/bin/python scripts/train_classification.py \
  -c configs/discriminative_training_compact.yaml \
  --split temporal_split \
  --tasks multitask_infections \
  --n-repeats 5
```

*Optional hyperparameter tuning*: run `scripts/train_optuna_pretrain.py` and `scripts/train_optuna.py` before step 2 to re-optimize hyperparameters on a new dataset or split.

### 3. Training tabular machine learning baselines

Trains Logistic Regression, Random Forest, and XGBoost baselines on the same splits and labels. By default this runs Optuna hyperparameter search once per task and horizon (pass `--fixed_hp` to skip Optuna and use config defaults instead), then fits `--n-repeats` runs:

```bash
.venv/bin/python scripts/train_classic_ml.py \
  -c configs/discriminative_classic_ml.yaml \
  --split temporal_split \
  --tasks infection_bacteria \
  --models logistic_regression random_forest xgboost \
  --n-repeats 5
```

### 4. Evaluation and downstream analysis

Run the analysis scripts in order after training completes:

```bash
# 1. Head-to-head statistical comparison
#    --n-repeats 5: computes 95% t-CIs and paired t-tests across the 5 runs
#    (omit --n-repeats, or if any model only has 1 run, falls back to patient-cluster bootstrapping)
.venv/bin/python scripts/analysis_comparison.py \
  --splits random_split temporal_split center_split \
  --tasks infection_bacteria \
  --proposed-model teav_tf \
  --contender-models logistic_regression random_forest xgboost \
  --n-repeats 5

# 2. Feature attribution (Integrated Gradients on the selected model)
.venv/bin/python scripts/analysis_interpretability.py \
  -c configs/discriminative_training_compact.yaml \
  --split temporal_split \
  --proposed-model teav_tf

# 3. Subgroup stratification and cohort clustering (on the selected model)
.venv/bin/python scripts/analysis_stratification.py \
  -c configs/discriminative_training_compact.yaml \
  --split temporal_split \
  --proposed-model teav_tf
```

For HPC execution, `scripts/train_all.sh` and `scripts/submit_*.sh` orchestrate these stages as parallel Slurm job arrays (calling `scripts/select_best_model.py` after parallel array repeats to link the highest validation-set checkpoint).
