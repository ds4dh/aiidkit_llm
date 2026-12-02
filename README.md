# AIIDKIT

End-to-end clinical risk modeling suite for solid-organ transplant recipients (`t-EAV-Transformer`, Classic ML baselines, preprocessing pipeline, and Dockerized web tool).

## Sub-Packages

| Sub-Package | Purpose | Guide |
| :--- | :--- | :--- |
| **`data_pipeline/`** | STCS `v4.0` preprocessing into portable `teav/`, `classic_ml/`, and `longitudinal/` stores | [data_pipeline/README.md](data_pipeline/README.md) |
| **`src/` + `scripts/` + `configs/`** | `t-EAV-Transformer` pre-training & multi-task fine-tuning, Classic ML baselines, 5-run comparisons, interpretability & stratification | [scripts/README.md](scripts/README.md) |
| **`web_tool/`** | Dockerized clinical decision-support interface using a pre-exported model & embeddings bundle | [web_tool/README.md](web_tool/README.md) |

## Repository Layout

```text
aiidkit/
├── data_pipeline/       # v4.0 preprocessing pipeline (separate Python 3.11 env)
├── src/                 # Core model, dynamic dataset loaders, and evaluation library
├── scripts/             # Training, Optuna HPO, comparison, and Slurm launchers
├── configs/             # YAML configurations for Transformer & Classic ML runs
├── web_tool/            # Flask UI, bundle exporter, and static assets
├── Dockerfile           # Minimal production image for web_tool
└── docker-compose.yml   # Local / server deployment for web_tool
```

## Quick Install (Modeling & Evaluation)

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/ds4dh/aiidkit_llm.git aiidkit
cd aiidkit
uv sync
```

See each sub-package README above for data placement, environment setup, and usage instructions.
