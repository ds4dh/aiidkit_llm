# AIIDKIT

End-to-end clinical risk modeling suite for longitudinal electronic health records, combining sequence-based deep learning models, tabular machine learning baselines, data preprocessing, and a Dockerized clinical decision-support web tool.

## Sub-Packages

| Sub-Package | Purpose | Directory |
| :--- | :--- | :--- |
| **Data Pipeline** | Preprocessing raw clinical tables into portable sequence and tabular stores | [data_pipeline/](data_pipeline/) |
| **Web Tool** | Dockerized clinical decision-support interface using a pre-exported model & embeddings bundle | [web_tool/](web_tool/) |

## Repository Layout

```text
aiidkit/
├── data_pipeline/       # Preprocessing pipeline (isolated Python environment)
├── src/                 # Core model architectures, dynamic dataset loaders, and evaluation utilities
├── scripts/             # Training, HPO, statistical comparison, interpretability, and Slurm launchers
├── configs/             # YAML configurations for sequence and tabular models
├── web_tool/            # Flask UI, bundle exporter, and static assets
├── Dockerfile           # Production container image for web_tool
└── docker-compose.yml   # Local / server deployment for web_tool
```

---

## Modeling & Evaluation

### 1. Setup & Data Placement

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/ds4dh/aiidkit_llm.git aiidkit
cd aiidkit
uv sync
```

Point `data_dir` in the YAML files under `configs/` to your preprocessed sequence and tabular data directories. Model checkpoints, predictions, and analysis outputs are written under `results/` (git-ignored).

### 2. Sequence Model Training

```bash
# 1. Self-supervised pre-training (MLM)
.venv/bin/python scripts/train_mlm.py \
  -c configs/discriminative_training_compact.yaml \
  -o '{"data_split_type":"temporal_split"}'

# 2. Multi-task fine-tuning
.venv/bin/python scripts/train_classification.py \
  -c configs/discriminative_training_compact.yaml \
  --tasks multitask_infections \
  -o '{"data_split_type":"temporal_split"}'
```

### 3. Tabular Machine Learning Baselines

```bash
# Hyperparameter optimization (Logistic Regression, Random Forest, XGBoost)
.venv/bin/python scripts/train_classic_ml.py \
  -c configs/discriminative_classic_ml.yaml \
  --tasks infection_bacteria \
  --models logistic_regression random_forest xgboost \
  -o '{"data_split_type":"temporal_split"}'

# Repeated multi-run evaluation reusing tuned hyperparameters
.venv/bin/python scripts/train_classic_ml.py \
  -c configs/discriminative_classic_ml.yaml \
  --tasks infection_bacteria \
  --reuse-best-params \
  --seeds 1234 1235 1236 1237 1238 \
  -o '{"data_split_type":"temporal_split"}'
```

### 4. Statistical Comparison & Analysis

```bash
# Multi-run comparison (95% confidence intervals, paired t-tests, calibration, ROC/PR/DCA plots)
.venv/bin/python scripts/analysis_comparison.py \
  --splits random_split temporal_split center_split \
  --tasks infection_bacteria \
  --proposed-model teav_tf \
  --contender-models logistic_regression random_forest xgboost \
  --seeds 1234 1235 1236 1237 1238
```

Additional analysis scripts under `scripts/`:
- `analysis_interpretability.py` — Feature attribution analysis
- `analysis_stratification.py` — Subgroup stratification and cohort clustering
- `select_best_model.py` — Links the best validation-set model across repeated runs for downstream analysis and web deployment
- `train_all.sh` & `submit_*.sh` — HPC Slurm orchestration scripts
