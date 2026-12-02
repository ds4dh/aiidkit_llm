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

### 1. Setup and data placement

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/ds4dh/aiidkit_llm.git aiidkit
cd aiidkit
uv sync
```

Set `data_dir` in the YAML files under `configs/` to your preprocessed sequence and tabular data directories. Model checkpoints, predictions, and analysis outputs are written under `results/` (git-ignored).

### 2. Training sequence models

The YAML configs ship with default hyperparameters previously selected via Optuna, so you can run pre-training and fine-tuning directly:

```bash
# 1. Self-supervised pre-training
.venv/bin/python scripts/train_mlm.py \
  -c configs/discriminative_training_compact.yaml \
  -o '{"data_split_type":"temporal_split"}'

# 2. Multi-task fine-tuning
.venv/bin/python scripts/train_classification.py \
  -c configs/discriminative_training_compact.yaml \
  --tasks multitask_infections \
  -o '{"data_split_type":"temporal_split"}'
```

*Optional hyperparameter tuning*: run `scripts/train_optuna_pretrain.py` and `scripts/train_optuna.py` before step 2 if you want to re-optimize hyperparameters on a new dataset or split.

### 3. Training tabular machine learning baselines

Trains Logistic Regression, Random Forest, and XGBoost baselines on the same splits and labels. By default this runs Optuna hyperparameter search per task and horizon (pass `--fixed_hp` to use the fixed defaults in the config instead):

```bash
.venv/bin/python scripts/train_classic_ml.py \
  -c configs/discriminative_classic_ml.yaml \
  --tasks infection_bacteria \
  --models logistic_regression random_forest xgboost \
  -o '{"data_split_type":"temporal_split"}'
```

### 4. Repeated runs for confidence intervals (optional)

For multi-run confidence intervals and paired significance tests instead of single-run bootstrapping, repeat training across multiple random seeds (for example, 5 runs):
- **Sequence models**: run `train_classification.py` once per seed with `-o '{"finetuner":{"seed":<seed>,"ft_subdir":"finetuning_seeds/seed_<seed>"}}'`.
- **Tabular baselines**: pass `--reuse-best-params --seeds 1234 1235 1236 1237 1238` to `train_classic_ml.py`.

When repeated sequence-model runs are used, run `select_best_model.py` once to link the highest validation-set checkpoint into the canonical `finetuning/` directory for single-model downstream analyses (interpretability, stratification, and web-tool export). This step is not needed after a single fine-tuning run:

```bash
.venv/bin/python scripts/select_best_model.py \
  --run-root results/transformer/temporal_split/<run_id> \
  --task multitask_infections \
  --seeds 1234 1235 1236 1237 1238
```

### 5. Evaluation and downstream analysis

Run the analysis scripts in order after training completes:

```bash
# 1. Head-to-head statistical comparison (pass --seeds for multi-run CIs and paired t-tests, or omit for bootstrap CIs)
.venv/bin/python scripts/analysis_comparison.py \
  --splits random_split temporal_split center_split \
  --tasks infection_bacteria \
  --proposed-model teav_tf \
  --contender-models logistic_regression random_forest xgboost \
  --seeds 1234 1235 1236 1237 1238

# 2. Feature attribution (Integrated Gradients on the selected model)
.venv/bin/python scripts/analysis_interpretability.py \
  -c configs/discriminative_training_compact.yaml \
  --data-split-type temporal_split \
  --proposed-model teav_tf

# 3. Subgroup stratification and cohort clustering (on the selected model)
.venv/bin/python scripts/analysis_stratification.py \
  -c configs/discriminative_training_compact.yaml \
  --data-split-type temporal_split \
  --proposed-model teav_tf
```

For HPC execution, `scripts/train_all.sh` and `scripts/submit_*.sh` orchestrate these stages as chained Slurm jobs.
