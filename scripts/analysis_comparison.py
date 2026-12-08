"""Head-to-head comparison of a proposed classification model against
contender baselines (e.g., t-EAV-transformer vs classic ML models).

Inputs: Use '{split}_predictions.csv' files written by the training
scripts (e.g., results/transformer/... and results/classic_ml/...).
Note: Field 'prob' in the csv files must mean P(event by horizon H).

Usage:
    python scripts/analysis_comparison.py \
        --proposed-model tf_raw_mt \
        --contender-models tf_raw_st logistic_regression random_forest xgboost

Models are declared in MODEL_REGISTRY (path_template / display / full / calibrated)
Unknown model names fall back to the classic_ml layout with a generated abbreviation.
Outputs land under results/analysis/comparison/.../<PROPOSED>-vs-<CONTENDERS>/.
Derived caches are invalidated from the input CSV fingerprints.
"""
import sys
import io
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import argparse
import functools
import hashlib
import json
import re
import yaml
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from scripts.script_utils import (
    build_patient_cluster_bootstrap_counts,
    calibrate_array_pair,
    calibrate_dataframe_pair,
    clustered_mcnemar_pvalue,
    paired_bootstrap_pr_auc_pvalue,
    vectorized_bootstrap_ap_and_roc,
    vectorized_bootstrap_counts,
)


# ================================================================================
# Command-line arguments
# ================================================================================

parser = argparse.ArgumentParser(description="Evaluation pipeline")
parser.add_argument(
    "--threshold_mode",
    choices=["global", "window_specific"],
    default="window_specific",
    help="Whether to use a single global threshold for all clinical windows or compute a separate threshold per window.",
)
parser.add_argument(
    "--target_recall",
    type=int,
    default=80,
    help="Target recall percentage (0-100) for threshold selection.",
)
parser.add_argument(
    "--workers",
    type=int,
    default=14,
    help="Number of threads used for bootstrap resampling (does not affect results).",
)
parser.add_argument(
    "--config", "-c",
    default=None,
    help="YAML training config used to discover active tasks when --tasks is omitted.",
)
parser.add_argument(
    "--tasks", "-t",
    nargs="+",
    default=None,
    # default from config when --tasks is omitted
    help="Outcome tasks to analyze (one comparison report per task). When the proposed "
         "model's predictions CSV carries a 'task' column (multi-task runs), this "
         "selects the corresponding head per task. E.g. --tasks infection_bacteria "
         "infection_grp_cmv",
)
parser.add_argument(
    "--proposed-model",
    default="teav_tf",
    help="Name of the proposed model (default: teav_tf). See MODEL_REGISTRY.",
)
parser.add_argument(
    "--contender-models",
    nargs="+",
    default=["logistic_regression", "random_forest", "xgboost"],
    help="List of contender/baseline model names (registry keys) to compare against the proposed model.",
)
parser.add_argument(
    "--run-id",
    default="teav_c8x384",
    help="Pre-training run id used to locate transformer-family result directories (default: teav_c8x384).",
)
parser.add_argument(
    "--results-dir",
    default="results",
    help="Directory containing all results.",
)
parser.add_argument(
    "--split",
    dest="splits",
    nargs="+",
    default=["random_split", "temporal_split", "center_split"],
    help="Data split strategy/strategies to include in the comparison.",
)
parser.add_argument(
    "--horizons",
    type=int,
    nargs="+",
    default=None,
    help="Optional explicit prediction horizons in days (e.g. --horizons 30 60 90 180 360 720 1800). "
         "Defaults to [30, 60, 90] for infections and [360, 720, 1800] for death/graft_loss.",
)
parser.add_argument(
    "--n-repeats",
    dest="n_repeats",
    type=int,
    default=1,
    help="Number of repeated runs (default: 1 = patient-cluster bootstrapping; >=2 uses seeds 1234..1234+N-1 for 95%% t-CIs and paired t-tests).",
)
args = parser.parse_args()

THRESHOLD_MODE = args.threshold_mode
TARGET_RECALL_INPUT = args.target_recall
TARGET_RECALL = TARGET_RECALL_INPUT / 100.0
THRESHOLD_TUNING_SET = "validation"
MAX_WORKERS = max(1, args.workers)
RESULTS_DIR = Path(args.results_dir)
SEEDS = [1234 + i for i in range(int(args.n_repeats))] if int(args.n_repeats) >= 2 else None


# ================================================================================
# Model registry for classification model comparison.
# Each entry four fields (identical for all models):
#   path_template : the FULL path (relative to RESULTS_DIR = --results-dir,
#                   default "results/")
#                   of the folder that DIRECTLY contains
#                   'validation_predictions.csv' and 'test_predictions.csv'.
#                   There is NO auto-discovery: the path you write here is
#                   exactly the folder that is read.
#                   Optional placeholders filled in by the script:
#                     {split}        random_split | temporal_split | center_split
#                     {run_id}       value of --run-id (pretraining run id)
#                     {task}         infection_bacteria | infection_virus
#                     {model}        the registry key itself
#                     {horizon:04d}  zero-padded horizon (0030, 0060, 0090),
#                                    for models storing one folder per horizon
#                   Literal path segments (like the hrz(...)/fuv(...) folder
#                   names below) are simply fixed directory names produced by
#                   the training scripts; keep or drop them as your output
#                   tree requires.
#                   If a template is horizon-independent, one CSV may hold
#                   several horizons: rows are filtered on its 'horizon'
#                   column. Required CSV columns: patient_id, fup, horizon,
#                   label, prob.
#   display       : short label (plot legend + output subfolder name).
#   full          : full model name (used in report text).
#   calibrated    : True  -> the script calibrates the probabilities in memory
#                            before computing metrics (Platt scaling: an
#                            L2-regularized logistic fit on validation
#                            logit-space probabilities, applied to the test
#                            set);
#                   False -> probabilities are used as-is.
# ================================================================================

_DEFAULT_FUV_TAG = "0000-0030-0060-0090-0120-0150-0180-0240-0300-0360-0540-0720-0900-1080-1440-1800-2700-3600"

MODEL_REGISTRY = {
    "teav_tf": dict(
        path_template=f"transformer/{{split}}/{{run_id}}_raw_stcond/finetuning/multitask_infections/hrz(0030-0060-0090)_fut(random)_fuv({_DEFAULT_FUV_TAG})",
        display="t-EAV-TF",
        folder_tag="teav_tf",
        full="t-EAV-Transformer",
        calibrated=True,
        val_tag="raw_stcond",
        multitask=True,
        multitask_scope="multitask_infections",
        results_subdir="transformer",
        run_id_override="teav_c8x384",
    ),
    "survival_transformer": dict(
        path_template=f"survival_transformer/{{split}}/{{run_id}}_raw/finetuning/{{task}}/hrz(0030-0060-0090)_fut(random)_fuv({_DEFAULT_FUV_TAG})",
        display="SURV",
        folder_tag="surv",
        full="t-EAV-Transformer (Survival)",
        calibrated=True,
        val_tag="raw",
        multitask=False,
        results_subdir="survival_transformer",
    ),
    "logistic_regression": dict(
        path_template=f"classic_ml/{{split}}/logistic_regression/{{task}}/hrz({{horizon:04d}})_fut(random)_fuv({_DEFAULT_FUV_TAG})",
        display="LR",
        folder_tag="lr",
        full="Logistic regression",
        calibrated=True,
    ),
    "random_forest": dict(
        path_template=f"classic_ml/{{split}}/random_forest/{{task}}/hrz({{horizon:04d}})_fut(random)_fuv({_DEFAULT_FUV_TAG})",
        display="RF",
        folder_tag="rf",
        full="Random forest",
        calibrated=True,
    ),
    "xgboost": dict(
        path_template=f"classic_ml/{{split}}/xgboost/{{task}}/hrz({{horizon:04d}})_fut(random)_fuv({_DEFAULT_FUV_TAG})",
        display="XGB",
        folder_tag="xgb",
        full="XGBoost",
        calibrated=True,
    ),
    "logistic_regression_eng": dict(
        path_template=f"classic_ml_engineered/{{split}}/logistic_regression/{{task}}/hrz({{horizon:04d}})_fut(random)_fuv({_DEFAULT_FUV_TAG})",
        display="LR (eng)",
        folder_tag="lr_eng",
        full="Logistic regression (engineered)",
        calibrated=True,
    ),
    "random_forest_eng": dict(
        path_template=f"classic_ml_engineered/{{split}}/random_forest/{{task}}/hrz({{horizon:04d}})_fut(random)_fuv({_DEFAULT_FUV_TAG})",
        display="RF (eng)",
        folder_tag="rf_eng",
        full="Random forest (engineered)",
        calibrated=True,
    ),
    "xgboost_eng": dict(
        path_template=f"classic_ml_engineered/{{split}}/xgboost/{{task}}/hrz({{horizon:04d}})_fut(random)_fuv({_DEFAULT_FUV_TAG})",
        display="XGB (eng)",
        folder_tag="xgb_eng",
        full="XGBoost (engineered)",
        calibrated=True,
    ),
}


_MODEL_ALIASES = {
    "lr": "logistic_regression",
    "rf": "random_forest",
    "xgb": "xgboost",
    "lr_eng": "logistic_regression_eng",
    "rf_eng": "random_forest_eng",
    "xgb_eng": "xgboost_eng",
}


def _registry_entry(name: str) -> dict:
    """Return registry metadata for a model, with a graceful fallback for unknown names."""
    canon = _MODEL_ALIASES.get(name, name)
    if canon in MODEL_REGISTRY:
        return dict(MODEL_REGISTRY[canon])
    disp = "".join(w[0].upper() for w in re.split(r"[_\-\s]+", name) if w) or name[:3].upper()
    print(f"[WARN] Model '{name}' not in MODEL_REGISTRY; assuming the default "
          f"classic_ml layout (classic_ml/<split>/{name}/<task>/hrz(<horizon>)_"
          f"fut(all)_fuv(...)) and display name '{disp}'. If that is not where "
          f"your CSVs are, add an explicit entry to MODEL_REGISTRY.")
    return dict(
        path_template=(f"classic_ml/{{split}}/{name}/{{task}}/"
                       "hrz({horizon:04d})_fut(all)_fuv(0000-0030-0060-0090-0180-0360)"),
        display=disp,
        folder_tag=name,
        full=name.replace("_", " ").capitalize(),
        calibrated=True,
    )


# ================================================================================
# Model parameters and derived paths
# ================================================================================

PROPOSED_MODEL = args.proposed_model
CONTENDER_MODELS = list(args.contender_models)
if PROPOSED_MODEL in CONTENDER_MODELS:
    raise ValueError(f"--proposed-model '{PROPOSED_MODEL}' must not also appear in --contender-models.")
if not CONTENDER_MODELS:
    raise ValueError("--contender-models must contain at least one model.")

MODEL_ENTRIES = {m: _registry_entry(m) for m in [PROPOSED_MODEL, *CONTENDER_MODELS]}
MODEL_RUN_ID = re.sub(r"_(raw|bin)(_stcond)?$", "", args.run_id.strip())
USE_CALIBRATED_PROBS = {m: e["calibrated"] for m, e in MODEL_ENTRIES.items()}
THRESHOLD_SUBFOLDER = f"rec-{TARGET_RECALL_INPUT}"
CALIB_SUBFOLDER = f"calib-{int(USE_CALIBRATED_PROBS[PROPOSED_MODEL])}"
ANALYSIS_DIR = RESULTS_DIR / "analysis" / "comparison" / "lt-1-3_vlt-3-10" / THRESHOLD_SUBFOLDER
MODEL_SET_TAG = (
    f"{MODEL_ENTRIES[PROPOSED_MODEL].get('folder_tag', PROPOSED_MODEL)}-vs-"
    + "-".join(MODEL_ENTRIES[m].get("folder_tag", m) for m in CONTENDER_MODELS)
)
ANALYSIS_SUBDIR = ANALYSIS_DIR / THRESHOLD_MODE / CALIB_SUBFOLDER / MODEL_SET_TAG
CACHE_DIR = ANALYSIS_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)



# ================================================================================
# Model comparison constants and utilities
# ================================================================================

ALL_MODELS = [PROPOSED_MODEL, *CONTENDER_MODELS]
PROPOSED_DISP = MODEL_ENTRIES[PROPOSED_MODEL]["display"]
def _resolve_tasks_from_config(config_arg: str | None) -> list[str]:
    """Extract individual task keys from a training YAML config (expanding multi-task entries)."""
    candidates = (
        [Path(config_arg)] if config_arg else [
            # Default training config (Option 1 multi-task)
            Path("configs/discriminative_training.yaml"),
            Path("configs/discriminative_classic_ml.yaml"),
        ]
    )
    resolved: list[str] = []
    for cfg_path in candidates:
        if not cfg_path.exists():
            continue
        with open(cfg_path, "r") as f:
            cfg = yaml.safe_load(f) or {}
        for t_key, t_specs in (cfg.get("prediction_tasks") or {}).items():
            sub_tasks = t_specs.get("tasks", [t_key]) if isinstance(t_specs, dict) else [t_key]
            for st in sub_tasks:
                if st not in resolved:
                    resolved.append(st)
        if config_arg and resolved:
            break
    return resolved or ["infection_bacteria", "infection_virus"]

TASKS = list(args.tasks) if args.tasks else _resolve_tasks_from_config(args.config)
SPLIT_TYPES = list(args.splits)
TARGET_HORIZONS = [int(h) for h in args.horizons] if args.horizons else [30, 60, 90]
LONG_TERM_ENDPOINT_HORIZONS = {
    "death": [int(h) for h in args.horizons] if args.horizons else [360, 720, 1800],
    "graft_loss": [int(h) for h in args.horizons] if args.horizons else [360, 720, 1800],
}


def _horizons_for_task(task: str) -> list[int]:
    if args.horizons:
        return [int(h) for h in args.horizons]
    return list(LONG_TERM_ENDPOINT_HORIZONS.get(task, TARGET_HORIZONS))

N_BOOTSTRAP = 2000

CLINICAL_WINDOWS = {
    "Perioperative\n(0-30 days)": (0, 30),
    "Opportunistic\n(31-180 days)": (31, 180),
    "Maintenance\n(181-360 days)": (181, 360),
    "Long-term\n(361-1080 days)": (361, 1080),
    "Very long-term\n(1081-3600 days)": (1081, 3600),
}
CONCISE_WINDOW_LABELS = ["POP", "OPT", "MTN", "LT", "VLT"]

MODEL_DISPLAY_MAP = {m: e["display"] for m, e in MODEL_ENTRIES.items()}
MODEL_FULLNAME_MAP = {m: e["full"] for m, e in MODEL_ENTRIES.items()}
BASELINE_FULL_NAME_MAP = {MODEL_DISPLAY_MAP[m]: m for m in CONTENDER_MODELS}
ALL_ABBREVS = {MODEL_DISPLAY_MAP[m] for m in ALL_MODELS}

MODEL_PLOT_ORDER = [*CONTENDER_MODELS, PROPOSED_MODEL]  # contenders first, proposed model last (highlighted in red).
CONTENDER_PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]
PROPOSED_COLOR = "#e23e3c"
COLORS = {
    **{m: CONTENDER_PALETTE[i % len(CONTENDER_PALETTE)] for i, m in enumerate(CONTENDER_MODELS)},
    PROPOSED_MODEL: PROPOSED_COLOR,
}

METRIC_MAPPING = [
    ("ROC-AUC", "↑"), ("PR-AUC", "↑"), ("ECE", "↓"),
    ("Spec@80%Sens", "↑"), ("Net Benefit", "↑"),
]
MAIN_METRIC_MAPPING = [
    ("ROC-AUC", "↑"), ("PR-AUC", "↑"), ("ECE", "↓"),
    ("Spec@80%Sens", "↑"), ("Net Benefit", "↑"),
]


# ================================================================================
# Cache logic (some computations are long)
# ================================================================================

CACHE_SCHEMA_VERSION = 10

def _predictions_csv_for_seed(model: str, split: str, task: str, dataset_split: str, horizon: int, seed: int | None = None) -> Path:
    """Resolve the exact CSV path for one model/split/task/horizon, optionally for a specific training seed."""
    canon = _predictions_csv(model, split, task, dataset_split, horizon)
    if seed is None:
        return canon
    entry = MODEL_ENTRIES[model]
    if "val_tag" in entry:
        # Transformer: replace `/finetuning/` with `/finetuning_seeds/seed_<seed>/`
        parts = list(canon.parts)
        for idx, part in enumerate(parts):
            if part == "finetuning":
                seed_path = Path(*parts[:idx], "finetuning_seeds", f"seed_{seed}", *parts[idx + 1:])
                return seed_path
        # Fallback if canonical path wasn't found via /finetuning/
        eff_run_id = entry.get("run_id_override", MODEL_RUN_ID)
        val_tag = entry["val_tag"]
        results_subdir = entry.get("results_subdir", "transformer")
        scope = entry.get("multitask_scope", task)
        seed_root = RESULTS_DIR / results_subdir / split / f"{eff_run_id}_{val_tag}" / "finetuning_seeds" / f"seed_{seed}" / scope
        cands = sorted(seed_root.glob(f"hrz(*)/{dataset_split}_predictions.csv"))
        if cands:
            return cands[-1]
        return seed_root / f"{dataset_split}_predictions.csv"
    # Classic ML: `<canon.parent>/seeds/seed_<seed>/<dataset_split>_predictions.csv`
    return canon.parent / "seeds" / f"seed_{seed}" / canon.name


def _predictions_csv(model: str, split: str, task: str, dataset_split: str, horizon: int) -> Path:
    """Resolve the exact CSV path for one model/split/task/horizon."""
    entry = MODEL_ENTRIES[model]
    eff_run_id = entry.get("run_id_override", MODEL_RUN_ID)
    rel = entry["path_template"].format(
        split=split, run_id=eff_run_id, task=task, model=model, horizon=horizon,
    )
    cand = RESULTS_DIR / rel / f"{dataset_split}_predictions.csv"
    if not cand.exists() and (task.startswith("infection_grp_") or task.startswith("grp_")):
        alt_task = task.replace("infection_grp_", "grp_", 1) if task.startswith("infection_grp_") else f"infection_{task}"
        alt_rel = entry["path_template"].format(
            split=split, run_id=eff_run_id, task=alt_task, model=model, horizon=horizon,
        )
        alt_cand = RESULTS_DIR / alt_rel / f"{dataset_split}_predictions.csv"
        if alt_cand.exists():
            return alt_cand
    is_tf_single = ("val_tag" in entry and not entry.get("multitask", False))
    is_tf_multi = ("val_tag" in entry and entry.get("multitask", False))
    if is_tf_single and cand.exists():
        return cand
    if is_tf_single or is_tf_multi:
        val_tag = entry["val_tag"]
        results_subdir = entry.get("results_subdir", "transformer")
        mt_scope = entry.get("multitask_scope", "domain")
        valid_cands = []
        if is_tf_single and cand.exists():
            valid_cands.append(cand)
        ft_root = RESULTS_DIR / results_subdir / split / f"{eff_run_id}_{val_tag}" / "finetuning"
        if ft_root.exists():
            for meta_file in sorted(ft_root.glob("*/*/run_metadata.json")):
                if "_fut(" in meta_file.parent.name and not any(
                    tag in meta_file.parent.name for tag in ("_fut(all)_", "_fut(random)_")
                ):
                    continue
                try:
                    meta = json.loads(meta_file.read_text())
                    tasks_in_run = meta.get("tasks", [])
                    run_task_key = meta.get("task_key", meta_file.parent.parent.name)
                    is_standalone_category = (
                        is_tf_multi and mt_scope in ("domain", "multitask_infections") and task in ("death", "graft_loss") and tasks_in_run == [task]
                    )
                    if is_tf_multi and len(tasks_in_run) <= 1 and not is_standalone_category:
                        continue
                    if is_tf_single and len(tasks_in_run) > 1:
                        continue
                    if task not in tasks_in_run:
                        continue
                    if meta.get("head_pairs"):
                        if [task, int(horizon)] not in [[str(t), int(h)] for t, h in meta["head_pairs"]]:
                            continue
                    elif meta.get("horizons"):
                        if int(horizon) not in [int(h) for h in meta["horizons"]]:
                            continue
                    mt_cand = meta_file.parent / f"{dataset_split}_predictions.csv"
                    if not mt_cand.exists():
                        continue
                    is_unified = (run_task_key == "multitask_unified")
                    is_other_pan = (
                        run_task_key in (
                            "multitask_all", "multitask_pan_clinical", "multitask_infections",
                            "multitask_longterm", "multitask_acute_13", "multitask_longterm_13",
                            "multitask_infections_11", "multitask_outcomes_2",
                        )
                        or len(tasks_in_run) > 6
                    )
                    if not is_tf_multi:
                        valid_cands.append(mt_cand)
                    elif mt_scope == "unified" and is_unified:
                        valid_cands.append(mt_cand)
                    elif mt_scope == run_task_key or is_standalone_category:
                        valid_cands.append(mt_cand)
                    elif mt_scope == "domain" and not is_unified and not is_other_pan:
                        valid_cands.append(mt_cand)
                except Exception:
                    continue
        if valid_cands:
            return max(valid_cands, key=lambda p: p.stat().st_mtime_ns)
        if cand.exists() and not (cand.parent / "run_metadata.json").exists():
            return cand
    if not cand.exists() and ("_fuv(" in str(cand.parent) or "_fut(" in str(cand.parent)):
        glob_pattern = re.sub(r"_fuv\([^)]*\)", "_fuv(*)", cand.parent.name)
        glob_pattern = re.sub(r"_fut\([^)]*\)", "_fut(*)", glob_pattern)
        fuv_cands = [
            d / f"{dataset_split}_predictions.csv"
            for d in cand.parent.parent.glob(glob_pattern)
            if (d / f"{dataset_split}_predictions.csv").exists()
        ]
        if fuv_cands:
            return max(fuv_cands, key=lambda p: p.stat().st_mtime_ns)
    return cand


def compute_param_hash(task: str, split: str, horizon) -> str:
    """Per-(task, split, horizon) cache hash — invariant to CLI `--tasks` or `--splits` subsets."""
    hs_list = _horizons_for_task(task) if horizon == "combined" else [int(horizon)]
    paths = []
    seed_iter = [None, *SEEDS] if SEEDS else [None]
    for model in ALL_MODELS:
        for h in hs_list:
            for ds in ("validation", "test"):
                for s in seed_iter:
                    p = _predictions_csv_for_seed(model, split, task, ds, h, seed=s)
                    if p.exists():
                        paths.append(p)
    paths = sorted(set(paths))
    csv_sig = "|".join(f"{p}:{p.stat().st_mtime_ns}:{p.stat().st_size}" for p in paths)
    sig_obj = {
        "schema": CACHE_SCHEMA_VERSION,
        "threshold_mode": THRESHOLD_MODE,
        "target_recall": TARGET_RECALL,
        "tuning_set": THRESHOLD_TUNING_SET,
        "calibration": USE_CALIBRATED_PROBS,
        "n_bootstrap": N_BOOTSTRAP,
        "seeds": SEEDS,
        "windows": CLINICAL_WINDOWS,
        "models": ALL_MODELS,
        "proposed_model": PROPOSED_MODEL,
        "contender_models": CONTENDER_MODELS,
        "horizons": hs_list,
        "run_id": MODEL_RUN_ID,
        "csv_sig": hashlib.sha256(csv_sig.encode()).hexdigest()[:12],
    }
    return hashlib.sha256(json.dumps(sig_obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


# ================================================================================
# Utility and path functions
# ================================================================================

def horizon_name(h):
    """Return a formatted string representation for the prediction horizon."""
    return f"horizon_{h:04d}d" if isinstance(h, int) else "horizon_combined"


def cache_path(task, split, hs, phash):
    """Generate path for numpy cache files."""
    return CACHE_DIR / f"plot_cache_v{CACHE_SCHEMA_VERSION}_{task}_{split}_{hs}_{phash}.npz"


def winners_path(task, split, hs, phash):
    """Generate path for JSON files storing statistical test winners."""
    return CACHE_DIR / f"winners_v{CACHE_SCHEMA_VERSION}_{task}_{split}_{hs}_{phash}.json"


def raw_cache(kind, *x):
    """Generate path for intermediate parquet data caches."""
    return CACHE_DIR / (kind + "_" + "_".join(map(str, x)) + ".parquet")


def ece(y, p, n_bins=10):
    """Calculate Expected Calibration Error (ECE)."""
    if len(y) == 0:
        return np.nan
    bins = np.linspace(0, 1, n_bins + 1)
    result = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if mask.any():
            result += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(result)


# ================================================================================
# Data loading functions
# ================================================================================

@functools.lru_cache(maxsize=6)
def _read_predictions_csv_cached(csv_path_str: str, mtime_ns: int, size: int) -> pd.DataFrame:
    """LRU-cached CSV reader so multi-hundred-MB multi-task prediction CSVs are parsed once."""
    return pd.read_csv(csv_path_str)


def _load_predictions_csv_slice(csv_path: Path, horizon: int, task: str | None = None) -> pd.DataFrame:
    """
    Read a tidy '{dataset_split}_predictions.csv' written by the training
    scripts and return the classic analysis schema:
        patient_id (= patient id), time_step (= fup), horizon, y_true, y_prob

    Multi-task prediction CSVs mix several outcome tasks in one file (extra
    'task' column): keep only the rows of the task under analysis.
    """
    st = csv_path.stat()
    df = _read_predictions_csv_cached(str(csv_path), int(st.st_mtime_ns), int(st.st_size))
    if "task" in df.columns and task is not None:
        df = df[df["task"] == task]
    df = df[df["horizon"] == horizon]
    if df.empty:
        return pd.DataFrame()
    return pd.DataFrame({
        "patient_id": df["patient_id"].astype(str),
        "time_step": df["fup"].astype(int),
        "horizon": df["horizon"].astype(int),
        "y_true": df["label"].astype(int),
        "y_prob": df["prob"].astype(float),
    }).reset_index(drop=True)


def load_model_predictions(model, task, split, dataset_split, horizon, seed: int | None = None):
    """Load a model's predictions from the tidy per-run '{dataset_split}_predictions.csv'.

    The only raw input this analysis uses: no raw datasets, no checkpoints.
    """
    if horizon == "combined":
        x = [load_model_predictions(model, task, split, dataset_split, h, seed=seed) for h in _horizons_for_task(task)]
        return (
            pd.concat([d for d in x if not d.empty], ignore_index=True)
            if any(not d.empty for d in x) else pd.DataFrame()
        )

    src = _predictions_csv_for_seed(model, split, task, dataset_split, horizon, seed=seed)
    if not src.exists():
        return pd.DataFrame()

    # Fingerprint the source CSV (mtime + size) in the cache key so that
    # regenerated CSVs or a different --run-id never serve stale parquet.
    st = src.stat()
    seed_tag = f"s{seed}" if seed is not None else "canon"
    cp = raw_cache("raw", model, task, split, dataset_split, horizon, seed_tag,
                   f"{int(st.st_mtime_ns)}_{st.st_size}")
    if cp.exists():
        try:
            return pd.read_parquet(cp)
        except Exception:
            pass

    df = _load_predictions_csv_slice(src, horizon, task=task)
    if not df.empty:
        tmp_cp = cp.with_suffix(f".{os.getpid()}.tmp.parquet")
        df.to_parquet(tmp_cp, index=False)
        os.replace(tmp_cp, cp)
    return df


# ================================================================================
# Evaluation and statistical metrics
# ================================================================================

def _filter_clinical_window(df: pd.DataFrame, lo: int, hi: int, task: str = "") -> pd.DataFrame:
    """Filter prediction frames strictly by the post-transplant landmark visit `lo <= time_step <= hi`.

    Ensures identical landmark visit cohorts across all prediction horizons (30d, 60d, 90d
    or 360d, 720d, 1800d) and across all tasks without dropping boundary follow-up visits.
    """
    if df.empty:
        return df
    return df[(df.time_step >= lo) & (df.time_step <= hi)]


def threshold(df, lo, hi, label, task=""):
    """Compute classification threshold based on target recall on `df` within `[lo, hi]`."""
    d = _filter_clinical_window(df, lo, hi, task=task)
    if d.empty or d.y_true.nunique() != 2:
        if df is not None and not df.empty and df.y_true.nunique() == 2:
            d = df
        else:
            return 0.5

    _, recall, thresholds = precision_recall_curve(d.y_true, d.y_prob)
    idx = np.where(recall[:-1] >= TARGET_RECALL)[0]
    if not len(idx):
        return float(thresholds[0]) if len(thresholds) else 0.5
    return float(thresholds[idx[-1]])


def _specificity_at_sensitivity(y: np.ndarray, p: np.ndarray, target_sens: float = TARGET_RECALL) -> float:
    """Specificity achieved at exact matched sensitivity (`target_sens`) on the ROC curve."""
    if np.unique(y).size < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y, p)
    fpr_at_target = float(np.interp(target_sens, tpr, fpr))
    return float(np.clip(1.0 - fpr_at_target, 0.0, 1.0))


def _standardized_net_benefit(y: np.ndarray, p: np.ndarray, p_t: float) -> float:
    """Standardized Net Benefit `NB(p_t) / prevalence` at clinical threshold `p_t`."""
    n = len(y)
    prev = float(np.mean(y == 1)) if n > 0 else 0.0
    if n == 0 or prev <= 0.0:
        return 0.0
    pt_safe = float(np.clip(p_t, 1e-4, 1.0 - 1e-4))
    b = p >= pt_safe
    tp = float(np.sum(b & (y == 1)))
    fp = float(np.sum(b & (y == 0)))
    nb = (tp / n) - (fp / n) * (pt_safe / (1.0 - pt_safe))
    return float(nb / prev)


def metric(y, p, t, kind, nb_threshold: float | None = None):
    """Evaluate specific performance metrics given labels, probabilities, and threshold."""
    if kind == "ROC-AUC":
        return roc_auc_score(y, p) if np.unique(y).size == 2 else 0.5
    if kind == "PR-AUC":
        return average_precision_score(y, p) if np.unique(y).size == 2 else 0.0
    if kind == "ECE":
        return ece(y, p)
    if kind == "Spec@80%Sens":
        return _specificity_at_sensitivity(y, p, target_sens=TARGET_RECALL)
    if kind == "Net Benefit":
        pt = nb_threshold if (nb_threshold is not None and np.isfinite(nb_threshold)) else float(np.mean(y == 1))
        return _standardized_net_benefit(y, p, pt)

    b = p >= t
    tp = np.sum(b & (y == 1))
    fp = np.sum(b & (y == 0))
    tn = np.sum(~b & (y == 0))
    fn = np.sum(~b & (y == 1))

    if kind == "Sensitivity":
        return tp / (tp + fn) if tp + fn else 0.0
    if kind == "Precision":
        return tp / (tp + fp) if tp + fp else 0.0
    if kind == "Specificity":
        return tn / (tn + fp) if tn + fp else 0.0
    raise ValueError(kind)


def _compute_slice_points_and_boots(
    df: pd.DataFrame, model: str, t: float, valid_counts: np.ndarray, nb_threshold: float | None = None
):
    """Return `(points_dict, boot_arrays_dict)` for all metrics on a single-horizon window slice."""
    y = df["y_true"].to_numpy()
    p = df[f"y_prob_{model}"].to_numpy()
    n_samples = len(y)
    pt = float(np.clip(nb_threshold if (nb_threshold is not None and np.isfinite(nb_threshold)) else np.mean(y == 1), 1e-4, 1.0 - 1e-4))
    kinds = [k for k, _ in METRIC_MAPPING]
    points = {k: float(metric(y, p, t, k, nb_threshold=pt)) for k in kinds}
    if valid_counts.shape[0] == 0:
        return points, {k: np.empty(0, dtype=np.float64) for k in kinds}

    ap_boot, roc_boot = vectorized_bootstrap_ap_and_roc(
        y_true=y, y_prob=p, counts=valid_counts, valid_boot_mask=None, compute_roc=True
    )

    n_bins = 10
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    binids = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    diff_mat = np.zeros((n_samples, n_bins), dtype=np.float64)
    diff_mat[np.arange(n_samples), binids] = y.astype(np.float64) - p.astype(np.float64)
    boot_totals = np.maximum(1.0, np.sum(valid_counts, axis=1))
    ece_boot = np.sum(np.abs(valid_counts @ diff_mat), axis=1) / boot_totals

    # Vectorized Specificity at matched TARGET_RECALL (80% sensitivity) inside each bootstrap resample
    order = np.argsort(-p, kind="mergesort")
    y_ord = y[order].astype(np.float64)
    c_ord = valid_counts[:, order]
    tp_cum = np.cumsum(c_ord * y_ord[None, :], axis=1)
    fp_cum = np.cumsum(c_ord * (1.0 - y_ord[None, :]), axis=1)
    pos_tot = np.maximum(1e-12, tp_cum[:, -1:])
    neg_tot = np.maximum(1e-12, fp_cum[:, -1])
    hit_idx = np.argmax(tp_cum >= TARGET_RECALL * pos_tot, axis=1)
    spec_at_sens_boot = np.clip(1.0 - fp_cum[np.arange(len(hit_idx)), hit_idx] / neg_tot, 0.0, 1.0)

    # Vectorized Standardized Net Benefit at frozen clinical threshold `pt`
    b_nb = p >= pt
    tp_nb = valid_counts @ (b_nb & (y == 1)).astype(np.float64)
    fp_nb = valid_counts @ (b_nb & (y == 0)).astype(np.float64)
    pos_nb = np.maximum(1e-12, valid_counts @ (y == 1).astype(np.float64))
    nb_boot = (tp_nb - fp_nb * (pt / (1.0 - pt))) / pos_nb

    return points, {
        "ROC-AUC": roc_boot,
        "PR-AUC": ap_boot,
        "ECE": ece_boot,
        "Spec@80%Sens": spec_at_sens_boot,
        "Net Benefit": nb_boot,
    }


def _two_sided_paired_boot_pvalue(boot_prop: np.ndarray, boot_cont: np.ndarray) -> float:
    """Symmetric two-sided paired cluster-bootstrap p-value with finite-sample +1 correction."""
    if len(boot_prop) == 0 or len(boot_prop) != len(boot_cont):
        return np.nan
    diffs = boot_prop - boot_cont
    if np.all(np.abs(diffs) < 1e-15):
        return 1.0
    n_b = float(len(diffs))
    p_le = (float(np.sum(diffs <= 0.0)) + 1.0) / (n_b + 1.0)
    p_ge = (float(np.sum(diffs >= 0.0)) + 1.0) / (n_b + 1.0)
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def aligned(dfs):
    """Align patient cohorts across all model dataframes (proposed model is the anchor)."""
    keys = ["patient_id", "time_step", "horizon", "y_true"]
    common = dfs[PROPOSED_MODEL][keys].drop_duplicates()
    for m in CONTENDER_MODELS:
        common = common.merge(dfs[m][keys].drop_duplicates(), on=keys, how="inner")

    if common.empty:
        raise RuntimeError("No common samples across all models")
    return {
        m: dfs[m].merge(common, on=keys, how="inner").sort_values(keys).reset_index(drop=True)
        for m in ALL_MODELS
    }


# ================================================================================
# Report structuring (ROC-AUC primary test + PR-AUC + Clustered McNemar)
# ================================================================================

def build_report_layout_and_mapping():
    """Build the row order and display-name mapping for the detailed CSV report."""
    metric_sort_order = ["Total evaluation frames"]
    row_cleaning_map = {"Total evaluation frames": "Total evaluation frames"}

    for m in CONTENDER_MODELS:
        disp = MODEL_DISPLAY_MAP[m]
        key_head = f"{PROPOSED_DISP} vs {disp}"
        metric_sort_order.append(key_head)
        row_cleaning_map[key_head] = key_head

        sub_metrics = [
            (f"  PR-AUC winner ({disp})", "  Statistical winner (PR-AUC)"),
            (f"  Threshold-free PR-AUC p-value ({disp})", f"  PR-AUC cluster-bootstrap p-value ({PROPOSED_DISP} vs {disp})"),
            (f"  Threshold-free PR-AUC q-value ({disp})", f"  PR-AUC cluster-bootstrap FDR q-value ({PROPOSED_DISP} vs {disp})"),
            (f"  Spec@80%Sens winner ({disp})", "  Statistical winner (Spec@80%Sens)"),
            (f"  Spec@80%Sens p-value ({disp})", f"  Spec@80%Sens paired p-value ({PROPOSED_DISP} vs {disp})"),
            (f"  Spec@80%Sens q-value ({disp})", f"  Spec@80%Sens FDR q-value ({PROPOSED_DISP} vs {disp})"),
            (f"  Net Benefit winner ({disp})", "  Statistical winner (Net Benefit)"),
            (f"  Net Benefit p-value ({disp})", f"  Net Benefit (ΔNB) paired p-value ({PROPOSED_DISP} vs {disp})"),
            (f"  Net Benefit q-value ({disp})", f"  Net Benefit (ΔNB) FDR q-value ({PROPOSED_DISP} vs {disp})"),
        ]
        for internal_key, clean_name in sub_metrics:
            metric_sort_order.append(internal_key)
            row_cleaning_map[internal_key] = clean_name

    for metric_prefix, arrow in METRIC_MAPPING:
        head_lbl = f"{metric_prefix} ({arrow})"
        metric_sort_order.append(head_lbl)
        row_cleaning_map[head_lbl] = head_lbl
        for model in ALL_MODELS:
            disp = MODEL_DISPLAY_MAP[model]
            metric_sort_order.append(f"  {head_lbl} ({disp})")
            row_cleaning_map[f"  {head_lbl} ({disp})"] = f"  {disp}"

    return metric_sort_order, row_cleaning_map


def fdr_and_reports(results, outdir, split, hs):
    """Apply Benjamini-Hochberg FDR separately within each statistical test family
    (`PR-AUC`, `Spec@80%Sens`, `Net Benefit`) and export detailed + main summary CSV reports.
    """
    test_fields = (
        ("PR-AUC", "  Threshold-free PR-AUC p-value ({disp})"),
        ("Spec@80%Sens", "  Spec@80%Sens p-value ({disp})"),
        ("Net Benefit", "  Net Benefit p-value ({disp})"),
    )
    q_map = {}
    for test_key, field_tmpl in test_fields:
        fam_entries = []
        for window_name, record in results.items():
            for m in CONTENDER_MODELS:
                disp = MODEL_DISPLAY_MAP[m]
                try:
                    p_val = float(record.get(field_tmpl.format(disp=disp), "NaN"))
                    if not np.isnan(p_val):
                        fam_entries.append({"window": window_name, "model": disp, "p_val": p_val})
                except ValueError:
                    pass
        if fam_entries:
            p_arr = np.asarray([e["p_val"] for e in fam_entries], dtype=np.float64)
            n_p = len(p_arr)
            order = np.argsort(p_arr)
            ranked = p_arr[order] * n_p / np.arange(1, n_p + 1, dtype=np.float64)
            ranked_monotone = np.minimum.accumulate(ranked[::-1])[::-1]
            q_vals = np.empty_like(p_arr)
            q_vals[order] = np.clip(ranked_monotone, 0.0, 1.0)
            for e, q in zip(fam_entries, q_vals):
                q_map[(e["window"], e["model"], test_key)] = float(q)

    def format_p_or_q(val):
        if np.isnan(val):
            return "NaN"
        return "< 0.001" if val < 0.001 else f"= {val:.3f}"

    def format_sci(val):
        return "NaN" if np.isnan(val) else f"{val:.3e}"

    main_table_data = {}
    for window_name, record in results.items():
        main_win_record = {"N frames": record["Total evaluation frames"]}

        for metric_prefix, arrow in MAIN_METRIC_MAPPING:
            head_lbl = f"{metric_prefix} ({arrow})"
            main_win_record[head_lbl] = ""
            for model in MODEL_PLOT_ORDER:
                disp = MODEL_DISPLAY_MAP[model]
                main_win_record[f"  {disp}_{head_lbl}"] = record.get(f"  {head_lbl} ({disp})", "")

        main_win_record["PR-AUC bootstrap statistical winner and p-value"] = ""
        main_win_record["Spec@80%Sens statistical winner and p-value"] = ""
        main_win_record["Net Benefit (ΔNB) statistical winner and p-value"] = ""

        for m in CONTENDER_MODELS:
            disp = MODEL_DISPLAY_MAP[m]

            for test_key, w_field, q_field in (
                ("PR-AUC", f"  PR-AUC winner ({disp})", f"  Threshold-free PR-AUC q-value ({disp})"),
                ("Spec@80%Sens", f"  Spec@80%Sens winner ({disp})", f"  Spec@80%Sens q-value ({disp})"),
                ("Net Benefit", f"  Net Benefit winner ({disp})", f"  Net Benefit q-value ({disp})"),
            ):
                q_val = q_map.get((window_name, disp, test_key), np.nan)
                raw_winner = record.get(w_field, "Tie")
                fin_winner = "Tie" if (np.isnan(q_val) or q_val >= 0.05) else raw_winner
                record[w_field] = fin_winner
                record[q_field] = format_sci(q_val)
                main_win_record[f"  {PROPOSED_DISP} vs {disp} ({test_key})"] = f"{fin_winner} (q {format_p_or_q(q_val)})"

        main_table_data[window_name] = main_win_record

    metric_sort_order, row_cleaning_map = build_report_layout_and_mapping()
    df_detailed = pd.DataFrame(results).reindex(metric_sort_order)
    df_detailed.index = df_detailed.index.map(row_cleaning_map)
    df_detailed.index.name = "Evaluation metric"
    df_detailed = df_detailed.fillna("")
    df_detailed.to_csv(outdir / f"{split}_{hs}_head_to_head_report.csv")

    main_rows_order = ["N frames"]
    for metric_prefix, arrow in MAIN_METRIC_MAPPING:
        head_lbl = f"{metric_prefix} ({arrow})"
        main_rows_order.append(head_lbl)
        for model in MODEL_PLOT_ORDER:
            main_rows_order.append(f"  {MODEL_DISPLAY_MAP[model]}_{head_lbl}")
    for hdr, tkey in (
        ("PR-AUC bootstrap statistical winner and p-value", "PR-AUC"),
        ("Spec@80%Sens statistical winner and p-value", "Spec@80%Sens"),
        ("Net Benefit (ΔNB) statistical winner and p-value", "Net Benefit"),
    ):
        main_rows_order.append(hdr)
        for m in CONTENDER_MODELS:
            main_rows_order.append(f"  {PROPOSED_DISP} vs {MODEL_DISPLAY_MAP[m]} ({tkey})")

    df_main = pd.DataFrame(main_table_data).reindex(main_rows_order)
    df_main.index.name = "Evaluation metric"
    df_main = df_main.fillna("")
    df_main.to_csv(outdir / f"{split}_{hs}_main_summary_report.csv")

    winners = {}
    for window_name in results:
        winners[window_name] = {}
        for m in CONTENDER_MODELS:
            disp = MODEL_DISPLAY_MAP[m]
            winners[window_name][disp] = {
                tkey: {
                    "winner": results[window_name].get(f"  {tkey} winner ({disp})", "Tie"),
                    "q_value": q_map.get((window_name, disp, tkey)),
                }
                for tkey in ("PR-AUC", "Spec@80%Sens", "Net Benefit")
            }

    return df_main, df_detailed, winners


# ================================================================================
# Main processing pipeline (per-horizon calibration + macro-averaged combined)
# ================================================================================

def _load_calibrated_horizon_pair(task: str, split: str, h: int, seed: int | None = None):
    """Load, align, and globally Platt-calibrate `(val, test)` for one single horizon `h`."""
    val_h = {m: load_model_predictions(m, task, split, "validation", h, seed=seed) for m in ALL_MODELS}
    test_h = {m: load_model_predictions(m, task, split, "test", h, seed=seed) for m in ALL_MODELS}
    if any(d.empty for d in val_h.values()) or any(d.empty for d in test_h.values()):
        return None, None
    val_h = aligned(val_h)
    test_h = aligned(test_h)
    for m in ALL_MODELS:
        if USE_CALIBRATED_PROBS[m]:
            val_h[m], test_h[m] = calibrate_dataframe_pair(df_val=val_h[m], df_test=test_h[m], prob_col="y_prob")
    return val_h, test_h


def process(task, split, horizon, outdir):
    """Run model evaluation pipeline for a specific task, split, and horizon."""
    hs = horizon_name(horizon)
    phash = compute_param_hash(task, split, horizon)
    cp = cache_path(task, split, hs, phash)
    wp = winners_path(task, split, hs, phash)
    main = outdir / f"{split}_{hs}_main_summary_report.csv"
    detailed = outdir / f"{split}_{hs}_head_to_head_report.csv"

    if cp.exists() and main.exists() and detailed.exists():
        try:
            with np.load(cp, allow_pickle=False) as z:
                if (
                    int(z["__schema_version__"]) != CACHE_SCHEMA_VERSION
                    or str(z["__param_hash__"]) != phash
                ):
                    raise RuntimeError("schema or parameter hash mismatch")
                payload = {k: z[k] for k in z.files}
            cache = {}
            for w in CLINICAL_WINDOWS:
                if payload.get(f"{w}_is_empty", False):
                    continue
                if f"{w}_time_step" in payload:
                    req = [
                        f"{w}_time_step", f"{w}_horizon", f"{w}_y_true", f"{w}_thresholds_json",
                        *[f"{w}_y_prob_{m}" for m in ALL_MODELS],
                    ]
                    missing = [k for k in req if k not in payload]
                    if missing:
                        raise KeyError(f"{w}: missing {missing}")
                    df = pd.DataFrame({
                        "time_step": payload[f"{w}_time_step"],
                        "horizon": payload[f"{w}_horizon"],
                        "y_true": payload[f"{w}_y_true"],
                        **{f"y_prob_{m}": payload[f"{w}_y_prob_{m}"] for m in ALL_MODELS},
                    })
                    cache[w] = (df, json.loads(str(payload[f"{w}_thresholds_json"])))
            print(f"[CACHE HIT] split={split}, horizon={hs}, hash={phash}")
            return cache, pd.read_csv(main, index_col="Evaluation metric")
        except Exception as exc:
            print(f"[CACHE INVALID] split={split}, horizon={hs}: {type(exc).__name__}: {exc}")
    else:
        print(f"[CACHE MISS] split={split}, horizon={hs}, hash={phash}")

    hs_list = _horizons_for_task(task) if horizon == "combined" else [int(horizon)]
    per_h_data: dict[int, tuple[dict, dict, dict]] = {}
    for h in hs_list:
        vh, th = _load_calibrated_horizon_pair(task, split, h, seed=None)
        if vh is None or th is None:
            continue
        tune_h = vh if THRESHOLD_TUNING_SET == "validation" else th
        glob_h = (
            {m: threshold(tune_h[m], 0, 9999, f"{m}@{h}d", task=task) for m in ALL_MODELS}
            if THRESHOLD_MODE == "global" else {}
        )
        per_h_data[h] = (vh, th, glob_h)

    if not per_h_data:
        print(f"[SKIP] missing predictions for {split}/{hs}")
        return None, None

    # Optional multi-seed evaluation: load calibrated (val, test) per seed for 5-run CIs & paired t-tests
    use_multi_seed = bool(SEEDS and len(SEEDS) >= 2)
    per_seed_h_data: dict[int, dict[int, tuple[dict, dict, dict]]] = {}
    if use_multi_seed:
        for s in SEEDS:
            s_data: dict[int, tuple[dict, dict, dict]] = {}
            for h in per_h_data:
                vh_s, th_s = _load_calibrated_horizon_pair(task, split, h, seed=s)
                if vh_s is None or th_s is None:
                    continue
                tune_s = vh_s if THRESHOLD_TUNING_SET == "validation" else th_s
                glob_s = (
                    {m: threshold(tune_s[m], 0, 9999, f"{m}@{h}d_s{s}", task=task) for m in ALL_MODELS}
                    if THRESHOLD_MODE == "global" else {}
                )
                s_data[h] = (vh_s, th_s, glob_s)
            if s_data:
                per_seed_h_data[s] = s_data
        if len(per_seed_h_data) < 2:
            print(f"[WARN] {split}/{hs}: fewer than 2 seed runs found ({len(per_seed_h_data)}); falling back to bootstrap.")
            use_multi_seed = False

    results = {}
    cache = {}
    payload = {}
    kinds = [k for k, _ in METRIC_MAPPING]

    for w, (lo, hi) in CLINICAL_WINDOWS.items():
        h_slices: dict[int, tuple[pd.DataFrame, dict[str, float]]] = {}
        for h, (vh, th, glob_h) in per_h_data.items():
            sub_h = (
                _filter_clinical_window(th[PROPOSED_MODEL], lo, hi, task=task)[
                    ["patient_id", "time_step", "horizon", "y_true", "y_prob"]
                ].rename(columns={"y_prob": f"y_prob_{PROPOSED_MODEL}"})
            )
            for m in CONTENDER_MODELS:
                x = (
                    _filter_clinical_window(th[m], lo, hi, task=task)[
                        ["patient_id", "time_step", "horizon", "y_prob"]
                    ].rename(columns={"y_prob": f"y_prob_{m}"})
                )
                sub_h = sub_h.merge(x, on=["patient_id", "time_step", "horizon"], how="inner")
            if sub_h.empty or sub_h.y_true.nunique() != 2:
                continue
            tune_h = vh if THRESHOLD_TUNING_SET == "validation" else th
            ts_h = {
                m: (glob_h[m] if THRESHOLD_MODE == "global" else threshold(tune_h[m], lo, hi, f"{m}@{h}d", task=task))
                for m in ALL_MODELS
            }
            h_slices[h] = (sub_h, ts_h)

        if not h_slices:
            print(f"[WINDOW SKIP] {split}/{hs}/{w}: empty or single-class test set")
            payload[f"{w}_is_empty"] = np.array(True)
            continue

        model_points: dict[str, dict[str, float]] = {}
        model_boots: dict[str, dict[str, np.ndarray]] = {}
        model_ci: dict[str, dict[str, tuple[float, float]]] = {}

        if use_multi_seed:
            from scipy import stats as scipy_stats
            # Compute per-seed macro-averaged metrics across horizons
            seed_vals: dict[str, dict[str, list[float]]] = {m: {k: [] for k in kinds} for m in ALL_MODELS}
            for s, s_data in sorted(per_seed_h_data.items()):
                s_h_slices: dict[int, tuple[pd.DataFrame, dict[str, float]]] = {}
                for h in h_slices:
                    if h not in s_data:
                        continue
                    vh_s, th_s, glob_s = s_data[h]
                    sub_hs = (
                        _filter_clinical_window(th_s[PROPOSED_MODEL], lo, hi, task=task)[
                            ["patient_id", "time_step", "horizon", "y_true", "y_prob"]
                        ].rename(columns={"y_prob": f"y_prob_{PROPOSED_MODEL}"})
                    )
                    for m in CONTENDER_MODELS:
                        xs = (
                            _filter_clinical_window(th_s[m], lo, hi, task=task)[
                                ["patient_id", "time_step", "horizon", "y_prob"]
                            ].rename(columns={"y_prob": f"y_prob_{m}"})
                        )
                        sub_hs = sub_hs.merge(xs, on=["patient_id", "time_step", "horizon"], how="inner")
                    if sub_hs.empty or sub_hs.y_true.nunique() != 2:
                        continue
                    tune_s = vh_s if THRESHOLD_TUNING_SET == "validation" else th_s
                    ts_hs = {
                        m: (glob_s[m] if THRESHOLD_MODE == "global" else threshold(tune_s[m], lo, hi, f"{m}@{h}d_s{s}", task=task))
                        for m in ALL_MODELS
                    }
                    s_h_slices[h] = (sub_hs, ts_hs)
                if not s_h_slices:
                    continue
                for m in ALL_MODELS:
                    per_h_m = []
                    for h, (sub_hs, ts_hs) in s_h_slices.items():
                        y_hs = sub_hs["y_true"].to_numpy(dtype=np.float64)
                        p_hs = sub_hs[f"y_prob_{m}"].to_numpy(dtype=np.float64)
                        t_hs = ts_hs[m]
                        val_win_h = _filter_clinical_window(s_data[h][0][PROPOSED_MODEL], lo, hi, task=task)
                        nb_pt = float(np.mean(val_win_h["y_true"] == 1)) if not val_win_h.empty else float(np.mean(y_hs == 1))
                        per_h_m.append({k: float(metric(y_hs, p_hs, t_hs, k, nb_threshold=nb_pt)) for k in kinds})
                    for k in kinds:
                        seed_vals[m][k].append(float(np.mean([d[k] for d in per_h_m])))

            for m in ALL_MODELS:
                model_points[m] = {}
                model_boots[m] = {}
                model_ci[m] = {}
                for k in kinds:
                    arr = np.asarray(seed_vals[m][k], dtype=np.float64)
                    arr = arr[np.isfinite(arr)]
                    model_boots[m][k] = arr
                    if arr.size >= 2:
                        pe = float(np.mean(arr))
                        se = float(np.std(arr, ddof=1) / np.sqrt(arr.size))
                        t_crit = float(scipy_stats.t.ppf(0.975, df=arr.size - 1))
                        low = (pe - t_crit * se) if k == "Net Benefit" else max(0.0, pe - t_crit * se)
                        high = min(1.0, pe + t_crit * se)
                        model_points[m][k] = pe
                        model_ci[m][k] = (low, high)
                    elif arr.size == 1:
                        pe = float(arr[0])
                        model_points[m][k] = pe
                        model_ci[m][k] = (pe, pe)
                    else:
                        model_points[m][k] = np.nan
                        model_ci[m][k] = (np.nan, np.nan)
        else:
            # Build ONE shared patient-cluster bootstrap over unique patients in this window
            all_win_pids = np.unique(np.concatenate([s["patient_id"].astype(str).to_numpy() for s, _ in h_slices.values()]))
            pid_to_cluster = {pid: idx for idx, pid in enumerate(all_win_pids)}
            n_clusters = len(all_win_pids)
            rng = np.random.default_rng(42)
            if n_clusters > 1:
                cluster_boot = rng.integers(0, n_clusters, size=(N_BOOTSTRAP, n_clusters))
                cluster_counts = vectorized_bootstrap_counts(cluster_boot, n_clusters)
            else:
                cluster_counts = None

            counts_by_h = {}
            joint_valid_mask = np.ones(N_BOOTSTRAP, dtype=bool)
            for h, (sub_h, _) in h_slices.items():
                y_h = sub_h["y_true"].to_numpy(dtype=np.float64)
                if cluster_counts is not None:
                    inv_h = np.array([pid_to_cluster[p] for p in sub_h["patient_id"].astype(str)], dtype=np.int64)
                    c_h = cluster_counts[:, inv_h]
                else:
                    c_h = vectorized_bootstrap_counts(rng.integers(0, len(y_h), size=(N_BOOTSTRAP, len(y_h))), len(y_h))
                pos_b = c_h @ y_h
                tot_b = np.sum(c_h, axis=1)
                counts_by_h[h] = c_h
                joint_valid_mask &= (pos_b > 0) & (pos_b < tot_b)

            # Compute per-horizon point estimates & bootstrap arrays, then equal-weight macro-average across horizons
            for m in ALL_MODELS:
                pts_per_h = []
                boots_per_h = []
                for h, (sub_h, ts_h) in h_slices.items():
                    val_win_h = _filter_clinical_window(per_h_data[h][0][PROPOSED_MODEL], lo, hi, task=task)
                    nb_pt = float(np.mean(val_win_h["y_true"] == 1)) if not val_win_h.empty else float(np.mean(sub_h["y_true"] == 1))
                    pts_h, b_h = _compute_slice_points_and_boots(sub_h, m, ts_h[m], counts_by_h[h][joint_valid_mask], nb_threshold=nb_pt)
                    pts_per_h.append(pts_h)
                    boots_per_h.append(b_h)
                model_points[m] = {k: float(np.mean([p[k] for p in pts_per_h])) for k in kinds}
                model_boots[m] = {
                    k: (np.mean(np.stack([b[k] for b in boots_per_h], axis=0), axis=0) if boots_per_h[0][k].size else np.empty(0))
                    for k in kinds
                }

        # Stack per-horizon slices (each carrying its own per-horizon threshold for McNemar & curve plotting)
        stacked_parts = []
        ts_by_horizon_json = {}
        for h, (sub_h, ts_h) in sorted(h_slices.items()):
            part = sub_h.copy()
            for m in ALL_MODELS:
                part[f"y_pred_{m}"] = (part[f"y_prob_{m}"].to_numpy() >= ts_h[m])
            stacked_parts.append(part)
            ts_by_horizon_json[str(h)] = {m: float(ts_h[m]) for m in ALL_MODELS}
        sub = pd.concat(stacked_parts, ignore_index=True)

        y_stack = sub["y_true"].to_numpy()
        pids_stack = sub["patient_id"].astype(str).to_numpy()
        rec = {"Total evaluation frames": len(sub)}

        for m in CONTENDER_MODELS:
            disp = MODEL_DISPLAY_MAP[m]

            def _paired_test(metric_key: str) -> tuple[float, str]:
                if use_multi_seed:
                    from scipy import stats as scipy_stats
                    v_prop = model_boots[PROPOSED_MODEL][metric_key]
                    v_cont = model_boots[m][metric_key]
                    if v_prop.size >= 2 and v_prop.size == v_cont.size:
                        p_val = 1.0 if np.allclose(v_prop, v_cont) else float(scipy_stats.ttest_rel(v_prop, v_cont).pvalue)
                    else:
                        p_val = np.nan
                else:
                    p_val = _two_sided_paired_boot_pvalue(model_boots[PROPOSED_MODEL][metric_key], model_boots[m][metric_key])
                tf_v, b_v = model_points[PROPOSED_MODEL][metric_key], model_points[m][metric_key]
                win = "NaN" if pd.isna(p_val) else ("Tie" if (p_val >= 0.05 or tf_v == b_v) else (PROPOSED_DISP if tf_v > b_v else disp))
                return p_val, win

            # 1) Threshold-free PR-AUC test
            p_pr, pr_winner = _paired_test("PR-AUC")
            # 2) Binary operating-point test: Specificity at matched 80% Sensitivity (ΔSpec | Sens=0.80)
            p_sp, sp_winner = _paired_test("Spec@80%Sens")
            # 3) Clinical utility operating-point test: Standardized Net Benefit (ΔNB at p_t = val prevalence)
            p_nb, nb_winner = _paired_test("Net Benefit")

            rec[f"{PROPOSED_DISP} vs {disp}"] = ""
            rec[f"  Threshold-free PR-AUC p-value ({disp})"] = f"{p_pr:.3e}" if not pd.isna(p_pr) else "NaN"
            rec[f"  PR-AUC winner ({disp})"] = pr_winner
            rec[f"  Spec@80%Sens p-value ({disp})"] = f"{p_sp:.3e}" if not pd.isna(p_sp) else "NaN"
            rec[f"  Spec@80%Sens winner ({disp})"] = sp_winner
            rec[f"  Net Benefit p-value ({disp})"] = f"{p_nb:.3e}" if not pd.isna(p_nb) else "NaN"
            rec[f"  Net Benefit winner ({disp})"] = nb_winner

        for metric_prefix, arrow in METRIC_MAPPING:
            head_lbl = f"{metric_prefix} ({arrow})"
            raw_estimates = {}
            string_outputs = {}
            rec[head_lbl] = ""
            for m in ALL_MODELS:
                pe = model_points[m][metric_prefix]
                if use_multi_seed:
                    low, high = model_ci[m][metric_prefix]
                    text = f"{pe:.2f} ({low:.2f}-{high:.2f})" if not pd.isna(low) else f"{pe:.2f} (NaN-NaN)"
                else:
                    b_vec = model_boots[m][metric_prefix]
                    if b_vec.size > 0:
                        low, high = (float(x) for x in np.percentile(b_vec, [2.5, 97.5]))
                        text = f"{pe:.2f} ({low:.2f}-{high:.2f})"
                    else:
                        low, high, text = pe, pe, f"{pe:.2f} (NaN-NaN)"
                raw_estimates[m] = pe
                string_outputs[m] = text
                payload[f"{w}_{m}_{metric_prefix}_pe"] = pe
                payload[f"{w}_{m}_{metric_prefix}_low"] = low
                payload[f"{w}_{m}_{metric_prefix}_high"] = high

            best_model = min(raw_estimates, key=raw_estimates.get) if metric_prefix == "ECE" else max(raw_estimates, key=raw_estimates.get)
            for m in ALL_MODELS:
                disp = MODEL_DISPLAY_MAP[m]
                text = string_outputs[m]
                if m == best_model:
                    text = f"**{text}**"
                rec[f"  {head_lbl} ({disp})"] = text

        sub_store = sub[["time_step", "horizon", "y_true", *[f"y_prob_{m}" for m in ALL_MODELS]]].copy()
        results[w] = rec
        cache[w] = (sub_store, ts_by_horizon_json)
        payload.update({
            f"{w}_is_empty": np.array(False),
            f"{w}_time_step": sub_store.time_step.values,
            f"{w}_horizon": sub_store.horizon.values,
            f"{w}_y_true": sub_store.y_true.values,
            f"{w}_thresholds_json": np.array(json.dumps(ts_by_horizon_json, sort_keys=True)),
        })
        payload.update({f"{w}_y_prob_{m}": sub_store[f"y_prob_{m}"].values for m in ALL_MODELS})

    if not results:
        return None, None

    df_main, df_detailed, winners = fdr_and_reports(results, outdir, split, hs)

    for w_name in CLINICAL_WINDOWS:
        for m in CONTENDER_MODELS:
            disp = MODEL_DISPLAY_MAP[m]
            for tkey in ("PR-AUC", "Spec@80%Sens", "Net Benefit"):
                payload[f"{w_name}_{disp}_{tkey}_winner"] = winners.get(w_name, {}).get(disp, {}).get(tkey, {}).get("winner", "Tie")

    payload["__schema_version__"] = np.array(CACHE_SCHEMA_VERSION)
    payload["__param_hash__"] = np.array(phash)
    np.savez_compressed(cp, **payload)
    wp.write_text(json.dumps(winners, indent=2, sort_keys=True, default=str))
    print(f"[CACHE SAVED] {cp.name}")

    with pd.option_context("display.max_colwidth", None, "display.max_rows", None):
        print(f"\n>>> MAIN SUMMARY REPORT: SPLIT [{split.upper()}] | HORIZON: {hs.upper()} <<<")
        print(df_main.to_markdown())

    return cache, df_main


# ================================================================================
# Visualization functions
# ================================================================================

def _nice_pr_axis(max_val: float) -> tuple[tuple[float, float], np.ndarray]:
    """Choose an unclipped PR-AUC y-limit and clean tick step across both rare and common endpoints."""
    for cap, step in ((0.08, 0.02), (0.15, 0.05), (0.25, 0.05), (0.35, 0.10), (0.50, 0.10), (0.70, 0.10), (1.02, 0.20)):
        if max_val <= cap * 0.96:
            top_tick = 1.0 if cap > 1.0 else cap
            return (0.0, cap), np.round(np.arange(0.0, top_tick + step * 0.1, step), 2)
    return (0.0, 1.02), np.arange(0.0, 1.05, 0.2)


def render_bars(task, horizon, outdir, hs, csv_summaries_in_memory=None):
    """Render grouped bar charts (rows 1-3: ROC-AUC, PR-AUC, Spec@80%Sens) + 3 test matrix rows (PR-AUC, Spec@80%, ΔNB)."""
    metrics_to_plot = [("ROC-AUC", "↑"), ("PR-AUC", "↑"), ("Spec@80%Sens", "↑")]

    csv_summary_by_split = csv_summaries_in_memory or {}
    npz_data_by_split = {}
    for split in SPLIT_TYPES:
        phash = compute_param_hash(task, split, horizon)
        cp = cache_path(task, split, hs, phash)
        if cp.exists():
            with np.load(cp, allow_pickle=True) as z:
                npz_data_by_split[split] = {k: z[k] for k in z.files}
        if split not in csv_summary_by_split:
            main_csv_path = outdir / f"{split}_{hs}_main_summary_report.csv"
            if main_csv_path.exists():
                df_csv = pd.read_csv(main_csv_path, index_col="Evaluation metric")
                csv_summary_by_split[split] = df_csv.fillna("")

    active_splits = [s for s in SPLIT_TYPES if s in npz_data_by_split or s in csv_summary_by_split] or list(SPLIT_TYPES)
    n_windows = len(CLINICAL_WINDOWS)
    n_splits = len(active_splits)
    n_metrics = len(metrics_to_plot)
    total_rows = n_metrics + 3
    row_height_ratios = [1.0, 1.0, 1.0, 0.78, 0.78, 0.78]

    window_keys = list(CLINICAL_WINDOWS.keys())

    # Compute ROC-AUC floor (default 0.4) while fixing upper y-limits to 0.9 (ROC-AUC) and 0.4 (PR-AUC)
    roc_lows = []
    for s in active_splits:
        cd = npz_data_by_split.get(s, {})
        for w in window_keys:
            for m in MODEL_PLOT_ORDER:
                if f"{w}_{m}_ROC-AUC_low" in cd:
                    roc_lows.append(float(cd[f"{w}_{m}_ROC-AUC_low"]))
    roc_floor = min(0.4, max(0.0, np.floor(min(roc_lows) * 10.0) / 10.0)) if roc_lows else 0.4

    metric_ylim_map = {
        "ROC-AUC": (roc_floor, 0.9),
        "PR-AUC": (0.0, 0.4),
        "Spec@80%Sens": (0.0, 1.02),
    }
    metric_yticks_map = {
        "ROC-AUC": np.round(np.arange(roc_floor, 0.95, 0.1), 2),
        "PR-AUC": np.round(np.arange(0.0, 0.45, 0.1), 2),
        "Spec@80%Sens": np.arange(0.0, 1.1, 0.2),
    }

    fig, axes = plt.subplots(
        total_rows, n_splits, figsize=(8.5 * n_splits, 25),
        gridspec_kw={"height_ratios": row_height_ratios}, squeeze=False,
    )

    for m_idx, (metric_prefix, arrow) in enumerate(metrics_to_plot):
        metric_label = f"{metric_prefix} ({arrow})"
        ylim = metric_ylim_map[metric_prefix]
        yticks = metric_yticks_map[metric_prefix]

        for s_idx, split in enumerate(active_splits):
            ax = axes[m_idx, s_idx]
            ax.set_axisbelow(True)
            ax.minorticks_off()

            split_title = split.replace("_", " ").capitalize()
            x_group_centers = np.arange(n_windows)
            n_models = len(MODEL_PLOT_ORDER)
            bar_width = min(0.20, 0.8 / max(n_models, 1))
            offsets = (np.arange(n_models) - (n_models - 1) / 2.0) * bar_width

            cache_dict = npz_data_by_split.get(split, {})

            if metric_prefix == "ROC-AUC":
                for w_i, _ in enumerate(window_keys):
                    lbl = "Random level" if (m_idx == 0 and s_idx == 0 and w_i == 0) else ""
                    ax.hlines(
                        y=0.50, xmin=w_i - 0.42, xmax=w_i + 0.42,
                        colors="black", linestyles="--", linewidth=1.8, zorder=3,
                        label=lbl,
                    )
            elif metric_prefix == "PR-AUC":
                for w_i, window_name in enumerate(window_keys):
                    y_key = f"{window_name}_y_true"
                    h_key = f"{window_name}_horizon"
                    if y_key in cache_dict:
                        y_arr = cache_dict[y_key]
                        if len(y_arr) > 0:
                            if h_key in cache_dict and len(np.unique(cache_dict[h_key])) > 1:
                                h_arr = cache_dict[h_key]
                                prev = float(np.mean([np.mean(y_arr[h_arr == u] == 1) for u in np.unique(h_arr)]))
                            else:
                                prev = float(np.mean(y_arr == 1))
                            ax.hlines(
                                y=prev, xmin=w_i - 0.42, xmax=w_i + 0.42,
                                colors="black", linestyles="--", linewidth=1.8, zorder=3,
                            )
            elif metric_prefix == "Spec@80%Sens":
                rand_spec = 1.0 - TARGET_RECALL
                for w_i, _ in enumerate(window_keys):
                    ax.hlines(
                        y=rand_spec, xmin=w_i - 0.42, xmax=w_i + 0.42,
                        colors="black", linestyles="--", linewidth=1.8, zorder=3,
                    )

            for m_model_idx, m in enumerate(MODEL_PLOT_ORDER):
                c_hex = COLORS[m]
                pes, yerr_low, yerr_high = [], [], []

                for window_name in window_keys:
                    pe_key = f"{window_name}_{m}_{metric_prefix}_pe"
                    low_key = f"{window_name}_{m}_{metric_prefix}_low"
                    high_key = f"{window_name}_{m}_{metric_prefix}_high"
                    if pe_key in cache_dict:
                        pe, low, high = float(cache_dict[pe_key]), float(cache_dict[low_key]), float(cache_dict[high_key])
                    else:
                        pe, low, high = np.nan, np.nan, np.nan

                    if np.isnan(pe):
                        pes.append(np.nan); yerr_low.append(0.0); yerr_high.append(0.0)
                    else:
                        pes.append(pe)
                        yerr_low.append(max(0.0, pe - low))
                        yerr_high.append(max(0.0, high - pe))

                ax.bar(
                    x_group_centers + offsets[m_model_idx], pes, width=bar_width,
                    yerr=[yerr_low, yerr_high], capsize=4,
                    error_kw={"elinewidth": 1.8, "capthick": 1.5, "zorder": 3},
                    color=c_hex, edgecolor="black", linewidth=1.0, alpha=0.85, zorder=2,
                    label=MODEL_FULLNAME_MAP[m] if (m_idx == 0 and s_idx == 0) else "",
                )

            ax.set_xticks(x_group_centers)
            ax.set_xticklabels(CONCISE_WINDOW_LABELS, fontsize=20, fontweight="bold")
            ax.set_ylim(ylim)
            ax.set_yticks(yticks)
            ax.grid(True, which="major", linestyle=":", color="#eeeeee", linewidth=1.0, alpha=0.9, axis="y", zorder=0)
            ax.grid(False, which="minor")

            if m_idx == 0:
                ax.set_title(split_title, fontsize=26, fontweight="bold", pad=18)
            if s_idx == 0:
                ax.set_ylabel(metric_label, fontsize=26, fontweight="bold", labelpad=22)
                ax.tick_params(axis="y", labelsize=20, length=6, width=1.0, left=True, labelleft=True, which="both")
                ax.tick_params(axis="x", length=6, width=1.0)
            else:
                ax.tick_params(axis="y", left=False, labelleft=False, which="both")
                ax.tick_params(axis="x", length=6, width=1.0)

    test_rows_info = [
        ("PR-AUC test", "PR-AUC"),
        ("NB test", "Net Benefit"),
        ("Spec@80% test", "Spec@80%Sens"),
    ]
    sub_baselines = [MODEL_DISPLAY_MAP[m] for m in CONTENDER_MODELS]
    y_positions = [0.0] if len(sub_baselines) <= 1 else list(np.linspace(0.65, -0.65, len(sub_baselines)))

    for test_idx, (test_row_label, test_type_key) in enumerate(test_rows_info):
        ax_row = n_metrics + test_idx
        for s_idx, split in enumerate(active_splits):
            ax = axes[ax_row, s_idx]
            ax.set_axisbelow(True)
            ax.minorticks_off()
            ax.set_xlim([-0.5, n_windows - 0.5])
            ax.set_ylim([-1.1, 1.1])
            ax.set_yticks(y_positions)
            ax.set_yticklabels([""] * len(y_positions))

            if s_idx == 0:
                ax.set_ylabel(test_row_label, fontsize=26, fontweight="bold", labelpad=22)
                ax.tick_params(axis="y", length=6, width=1.0, left=True, labelleft=False, which="both")
                ax.tick_params(axis="x", length=6, width=1.0)
                for b_idx, base_disp in enumerate(sub_baselines):
                    ax.text(
                        -0.03, y_positions[b_idx], f"vs\n{base_disp}",
                        transform=ax.get_yaxis_transform(), ha="right", va="center",
                        fontsize=20, color="#222222",
                    )
            else:
                ax.tick_params(axis="y", left=False, labelleft=False, which="both")
                ax.tick_params(axis="x", length=6, width=1.0)

            ax.set_xticks(np.arange(n_windows))
            ax.set_xticklabels(CONCISE_WINDOW_LABELS, fontsize=20, fontweight="bold")
            for y_pos in y_positions:
                ax.axhline(y_pos, color="#eeeeee", linestyle=":", linewidth=1.0, zorder=0)

            df_summary = csv_summary_by_split.get(split, pd.DataFrame())
            cache_dict = npz_data_by_split.get(split, {})

            for w_idx, window_name in enumerate(window_keys):
                for b_idx, base_disp in enumerate(sub_baselines):
                    winner_token = None
                    row_key_unique = f"  {PROPOSED_DISP} vs {base_disp} ({test_type_key})"
                    col_match = None
                    if not df_summary.empty:
                        w_prefix = window_name.split("\n")[0].strip()
                        for col in df_summary.columns:
                            if col.strip().startswith(w_prefix):
                                col_match = col
                                break
                    if not df_summary.empty and row_key_unique in df_summary.index and col_match:
                        cell_val = str(df_summary.loc[row_key_unique, col_match]).strip()
                        if "(" in cell_val:
                            winner_token = cell_val.split("(")[0].strip()
                        elif cell_val in ALL_ABBREVS | {"Tie"}:
                            winner_token = cell_val
                    if not winner_token:
                        cache_key = f"{window_name}_{base_disp}_{test_type_key}_winner"
                        winner_token = str(cache_dict.get(cache_key, "Tie"))

                    if winner_token == PROPOSED_DISP:
                        face_c, edge_c, alpha_v = PROPOSED_COLOR, "#333333", 0.85
                    elif winner_token in sub_baselines:
                        full_name = BASELINE_FULL_NAME_MAP.get(winner_token, winner_token)
                        face_c, edge_c, alpha_v = COLORS.get(full_name, "#f0f0f0"), "#333333", 0.85
                    else:
                        face_c, edge_c, alpha_v = "#f0f0f0", "#cccccc", 0.95

                    slot_label = "TF" if winner_token == PROPOSED_DISP else winner_token
                    ax.add_patch(plt.Rectangle(
                        (w_idx - 0.38, y_positions[b_idx] - 0.25), 0.76, 0.50,
                        facecolor=face_c, edgecolor=edge_c, linewidth=1.0, alpha=alpha_v, zorder=2,
                    ))
                    ax.text(w_idx, y_positions[b_idx], slot_label, ha="center", va="center",
                            fontsize=16, fontweight="bold", color="#000000", zorder=3)

            for k in range(n_windows - 1):
                ax.axvline(k + 0.5, color="#dddddd", linestyle="--", linewidth=1.0, zorder=1)

    fig.align_ylabels(axes[:, 0])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.014),
            ncol=len(handles), fontsize=22, frameon=True, framealpha=0.9, borderpad=0.25,
        )

    acronym_explanation = "Clinical phases:  POP = Perioperative  |  OPT = Opportunistic  |  MTN = Maintenance  |  LT = Long-term  |  VLT = Very long-term"
    fig.text(
        0.5, 0.973, acronym_explanation, ha="center", va="center", fontsize=22, color="black",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8f8f8", edgecolor="#cccccc", alpha=0.9),
    )

    plt.subplots_adjust(top=0.935, hspace=0.25, wspace=0.06)
    fig.savefig(outdir / f"matrix_bar_performance_comparison_{hs}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def render_curves(cache, outdir, hs):
    """Render ROC, PR, and Decision Curve Analysis (DCA) grids (macro-averaged across horizons when combined)."""
    active_splits = [s for s in SPLIT_TYPES if s in cache and cache[s]] or list(SPLIT_TYPES)
    n_windows = len(CLINICAL_WINDOWS)
    n_splits = len(active_splits)

    fig_roc, axes_roc = plt.subplots(n_windows, n_splits, figsize=(7.5 * n_splits, 4.5 * n_windows), squeeze=False)
    fig_pr, axes_pr = plt.subplots(n_windows, n_splits, figsize=(7.5 * n_splits, 4.5 * n_windows), squeeze=False)
    fig_dca, axes_dca = plt.subplots(n_windows, n_splits, figsize=(7.5 * n_splits, 4.5 * n_windows), squeeze=False)

    fpr_grid = np.linspace(0.0, 1.0, 201)
    rec_grid = np.linspace(0.0, 1.0, 201)

    for w_idx, window_name in enumerate(CLINICAL_WINDOWS):
        prevalences = []
        for split in active_splits:
            if split in cache and window_name in cache[split]:
                sub_df, _ = cache[split][window_name]
                if len(sub_df) > 0:
                    uniq_h = np.unique(sub_df.horizon.values)
                    p_w = float(np.mean([np.mean(sub_df.y_true.values[sub_df.horizon.values == u] == 1) for u in uniq_h]))
                    prevalences.append(p_w)

        max_prev = max(prevalences) if prevalences else 0.01
        upper_ylim = max(max_prev * 1.10, 0.005)
        lower_ylim = -0.15 * upper_ylim
        # Choose a clean tick step (~4-5 ticks from 0 up to upper_ylim) without inflating upper_ylim
        raw_step = upper_ylim / 4.0
        mag = 10.0 ** np.floor(np.log10(max(raw_step, 1e-6)))
        norm = raw_step / mag
        nice = 1.0 if norm <= 1.25 else (2.0 if norm <= 2.5 else (2.5 if norm <= 3.5 else (5.0 if norm <= 7.5 else 10.0)))
        step = nice * mag
        dca_yticks = np.round(np.arange(0.0, upper_ylim + step * 1e-6, step), 5)
        dca_min_t = max(0.001, round(0.05 * max_prev, 4))
        # Zoom x-axis to 2.5x row max prevalence (so 'Treat all' crosses 0 around ~40% width), capped at 0.45
        dca_max_t = min(0.45, max(0.05, round(2.5 * max_prev, 2)))
        dca_thresh = np.linspace(dca_min_t, dca_max_t, 80)
        dca_fmt = "%.3f" if step < 0.01 else "%.2f"

        for s_idx, split in enumerate(active_splits):
            ax_roc, ax_pr, ax_dca = axes_roc[w_idx, s_idx], axes_pr[w_idx, s_idx], axes_dca[w_idx, s_idx]
            split_title = split.replace("_", " ").capitalize()

            for ax in (ax_roc, ax_pr, ax_dca):
                ax.set_axisbelow(True)
                ax.minorticks_off()

            if split not in cache or window_name not in cache[split]:
                for ax, lbl in [(ax_roc, "Sensitivity"), (ax_pr, "Precision"), (ax_dca, "Net benefit")]:
                    ax.text(0.5, 0.5, "Not applicable for this horizon", fontsize=20, color="darkred",
                            ha="center", va="center", weight="bold")
                    ax.set_xlim([0.0, 1.0]); ax.set_ylim([0.0, 1.0]); ax.grid(False)
                    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
                    if w_idx == 0:
                        ax.set_title(split_title, fontsize=26, fontweight="bold", pad=18)
                    if s_idx == 0:
                        ax.set_ylabel(f"{window_name}\n\n{lbl}", fontsize=26, fontweight="bold", labelpad=16)
                continue

            sub_df, _ = cache[split][window_name]
            uniq_hs = [u for u in sorted(np.unique(sub_df.horizon.values)) if np.unique(sub_df.y_true.values[sub_df.horizon.values == u]).size == 2]
            is_multi_h = len(uniq_hs) > 1
            prevalence = float(np.mean([np.mean(sub_df.y_true.values[sub_df.horizon.values == u] == 1) for u in uniq_hs])) if uniq_hs else 0.0

            # --- ROC Curves ---
            for m in MODEL_PLOT_ORDER:
                c_hex = COLORS[m]
                label = MODEL_FULLNAME_MAP[m] if (w_idx == 0 and s_idx == 0) else ""
                if is_multi_h:
                    tprs = []
                    for u in uniq_hs:
                        msk = sub_df.horizon.values == u
                        fpr_u, tpr_u, _ = roc_curve(sub_df.y_true.values[msk], sub_df[f"y_prob_{m}"].values[msk])
                        tpr_interp = np.interp(fpr_grid, fpr_u, tpr_u)
                        tpr_interp[0] = 0.0
                        tprs.append(tpr_interp)
                    ax_roc.plot(fpr_grid, np.mean(tprs, axis=0), label=label, color=c_hex, lw=3.5, zorder=2)
                elif uniq_hs:
                    msk = sub_df.horizon.values == uniq_hs[0]
                    fpr, tpr, _ = roc_curve(sub_df.y_true.values[msk], sub_df[f"y_prob_{m}"].values[msk])
                    ax_roc.plot(fpr, tpr, label=label, color=c_hex, lw=3.5, zorder=2)
            ax_roc.plot(
                [0, 1], [0, 1], linestyle="--", color="gray", alpha=0.5, lw=2.0,
                label="Random" if (w_idx == 0 and s_idx == 0) else "", zorder=1
            )
            ax_roc.set_xlim([0.0, 1.0])
            ax_roc.set_ylim([0.0, 1.05])
            ax_roc.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax_roc.grid(True, which="major", linestyle=":", color="#eeeeee", linewidth=1.0, alpha=0.9, axis="y", zorder=0)
            ax_roc.grid(False, which="minor")

            if w_idx == 0:
                ax_roc.set_title(split_title, fontsize=26, fontweight="bold", pad=18)
            if s_idx == 0:
                ax_roc.set_ylabel(f"{window_name}\n\nSensitivity", fontsize=26, fontweight="bold", labelpad=16)
                ax_roc.tick_params(axis="y", labelsize=20, length=6, width=1.0, left=True, labelleft=True, which="both")
                ax_roc.tick_params(axis="x", labelsize=20, length=6, width=1.0)
            else:
                ax_roc.tick_params(axis="y", left=False, labelleft=False, which="both")
                ax_roc.tick_params(axis="x", labelsize=20, length=6, width=1.0)
            if w_idx == n_windows - 1:
                ax_roc.set_xlabel("1.0 - Specificity", fontsize=24, fontweight="bold", labelpad=14)

            # --- PR Curves ---
            for m in MODEL_PLOT_ORDER:
                c_hex = COLORS[m]
                label = MODEL_FULLNAME_MAP[m] if (w_idx == 0 and s_idx == 0) else ""
                if is_multi_h:
                    precs = []
                    for u in uniq_hs:
                        msk = sub_df.horizon.values == u
                        p_u, r_u, _ = precision_recall_curve(sub_df.y_true.values[msk], sub_df[f"y_prob_{m}"].values[msk])
                        # Step-exact right-continuous precision envelope on ascending recall grid
                        r_asc, p_asc = r_u[::-1], np.maximum.accumulate(p_u)[::-1]
                        idx_step = np.clip(np.searchsorted(r_asc, rec_grid, side="left"), 0, len(p_asc) - 1)
                        precs.append(p_asc[idx_step])
                    ax_pr.plot(rec_grid, np.mean(precs, axis=0), label=label, color=c_hex, lw=3.5, zorder=2)
                elif uniq_hs:
                    msk = sub_df.horizon.values == uniq_hs[0]
                    prec_arr, rec_arr, _ = precision_recall_curve(sub_df.y_true.values[msk], sub_df[f"y_prob_{m}"].values[msk])
                    ax_pr.plot(rec_arr, prec_arr, label=label, color=c_hex, lw=3.5, drawstyle="steps-pre", zorder=2)
            ax_pr.axhline(
                prevalence, linestyle="--", color="gray", alpha=0.6, lw=2.0,
                label="Random" if (w_idx == 0 and s_idx == 0) else "", zorder=1
            )
            ax_pr.set_xlim([0.0, 1.0])
            ax_pr.set_ylim([0.0, 1.05])
            ax_pr.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax_pr.grid(True, which="major", linestyle=":", color="#eeeeee", linewidth=1.0, alpha=0.9, axis="y", zorder=0)
            ax_pr.grid(False, which="minor")

            if w_idx == 0:
                ax_pr.set_title(split_title, fontsize=26, fontweight="bold", pad=18)
            if s_idx == 0:
                ax_pr.set_ylabel(f"{window_name}\n\nPrecision", fontsize=26, fontweight="bold", labelpad=16)
                ax_pr.tick_params(axis="y", labelsize=20, length=6, width=1.0, left=True, labelleft=True, which="both")
                ax_pr.tick_params(axis="x", labelsize=20, length=6, width=1.0)
            else:
                ax_pr.tick_params(axis="y", left=False, labelleft=False, which="both")
                ax_pr.tick_params(axis="x", labelsize=20, length=6, width=1.0)
            if w_idx == n_windows - 1:
                ax_pr.set_xlabel("Recall", fontsize=24, fontweight="bold", labelpad=14)

            # --- DCA Curves ---
            ax_dca.plot(dca_thresh, np.zeros_like(dca_thresh), color="#1a1a1a", linestyle="--", lw=3.5,
                        label="Treat none" if (w_idx == 0 and s_idx == 0) else "", zorder=1)
            treat_all_nb = np.mean(
                [
                    (np.mean(sub_df.y_true.values[sub_df.horizon.values == u] == 1))
                    - (1.0 - np.mean(sub_df.y_true.values[sub_df.horizon.values == u] == 1)) * (dca_thresh / (1.0 - dca_thresh))
                    for u in uniq_hs
                ],
                axis=0,
            ) if uniq_hs else np.zeros_like(dca_thresh)
            ax_dca.plot(dca_thresh, treat_all_nb, color="#a0a0a0", linestyle="--", lw=3.5,
                        label="Treat all" if (w_idx == 0 and s_idx == 0) else "", zorder=1)

            for m in MODEL_PLOT_ORDER:
                c_hex = COLORS[m]
                label = MODEL_FULLNAME_MAP[m] if (w_idx == 0 and s_idx == 0) else ""
                nbs_h = []
                for u in uniq_hs:
                    msk = sub_df.horizon.values == u
                    y_u = sub_df.y_true.values[msk]
                    p_u = sub_df[f"y_prob_{m}"].values[msk]
                    n_u = float(len(y_u))
                    pred_mat = p_u[:, None] >= dca_thresh[None, :]
                    tp_vec = np.sum(pred_mat & (y_u[:, None] == 1), axis=0) / n_u
                    fp_vec = np.sum(pred_mat & (y_u[:, None] == 0), axis=0) / n_u
                    nbs_h.append(tp_vec - fp_vec * (dca_thresh / (1.0 - dca_thresh)))
                if nbs_h:
                    ax_dca.plot(dca_thresh, np.mean(nbs_h, axis=0), label=label, color=c_hex, lw=3.5, zorder=2)

            ax_dca.set_xlim([0.0, dca_max_t])
            ax_dca.set_ylim([lower_ylim, upper_ylim])
            ax_dca.set_yticks(dca_yticks)
            ax_dca.yaxis.set_major_formatter(ticker.FormatStrFormatter(dca_fmt))
            ax_dca.grid(True, which="major", linestyle=":", color="#eeeeee", linewidth=1.0, alpha=0.9, axis="y", zorder=0)
            ax_dca.grid(False, which="minor")

            if w_idx == 0:
                ax_dca.set_title(split_title, fontsize=26, fontweight="bold", pad=18)
            if s_idx == 0:
                ax_dca.set_ylabel(f"{window_name}\n\nNet benefit", fontsize=26, fontweight="bold", labelpad=16)
                ax_dca.tick_params(axis="y", labelsize=20, length=6, width=1.0, left=True, labelleft=True, which="both")
                ax_dca.tick_params(axis="x", labelsize=20, length=6, width=1.0)
            else:
                ax_dca.tick_params(axis="y", left=False, labelleft=False, which="both")
                ax_dca.tick_params(axis="x", labelsize=20, length=6, width=1.0)
            if w_idx == n_windows - 1:
                ax_dca.set_xlabel("Threshold probability", fontsize=24, fontweight="bold", labelpad=14)

    for fig_obj, ax_grid in [(fig_roc, axes_roc), (fig_pr, axes_pr), (fig_dca, axes_dca)]:
        handles, labels = ax_grid[0, 0].get_legend_handles_labels()
        if handles:
            bbox_x = 0.5 if fig_obj is fig_dca else 0.544
            fig_obj.legend(
                handles, labels, loc="upper center", bbox_to_anchor=(bbox_x, 1.04),
                ncol=len(handles), fontsize=24, frameon=True, framealpha=0.9,
            )

    fig_roc.align_ylabels(axes_roc[:, 0])
    fig_pr.align_ylabels(axes_pr[:, 0])
    fig_dca.align_ylabels(axes_dca[:, 0])

    fig_roc.tight_layout()
    fig_roc.savefig(outdir / f"matrix_roc_comparison_curves_{hs}.png", dpi=200, bbox_inches="tight")
    plt.close(fig_roc)

    fig_pr.tight_layout()
    fig_pr.savefig(outdir / f"matrix_pr_comparison_curves_{hs}.png", dpi=200, bbox_inches="tight")
    plt.close(fig_pr)

    fig_dca.tight_layout()
    fig_dca.savefig(outdir / f"matrix_dca_comparison_curves_{hs}.png", dpi=200, bbox_inches="tight")
    plt.close(fig_dca)
    
    
# ================================================================================
# Pipeline orchestration
# ================================================================================

def pipeline(task, horizon):
    """Execute evaluation and visualization pipeline for a given task and horizon."""
    hs = horizon_name(horizon)
    outdir = ANALYSIS_SUBDIR / task / hs
    outdir.mkdir(parents=True, exist_ok=True)
    cache = {}
    csv_summaries = {}
    prevalence_records = []

    for split in SPLIT_TYPES:
        wc, df_main = process(task, split, horizon, outdir)
        if wc is not None:
            cache[split] = wc
            csv_summaries[split] = df_main

            # Extract test set prevalence for each clinical window (period)
            for window_name, (sub_df, _) in wc.items():
                y_true = sub_df["y_true"].to_numpy()
                uniq_hs = sorted(int(u) for u in np.unique(sub_df["horizon"])) if "horizon" in sub_df.columns else []
                if len(uniq_hs) > 1:
                    prevs_h = [
                        float(np.mean(y_true[sub_df["horizon"].to_numpy() == u] == 1))
                        for u in uniq_hs
                        if np.sum(sub_df["horizon"].to_numpy() == u) > 0
                    ]
                    prev = float(np.mean(prevs_h)) if prevs_h else np.nan
                    n_total = len(y_true)
                    n_pos = int(np.sum(y_true == 1))
                else:
                    n_total = len(y_true)
                    n_pos = int(np.sum(y_true == 1))
                    prev = float(n_pos / n_total) if n_total > 0 else np.nan

                # Format period to single line for cleaner display
                clean_period = window_name.replace("\n", " ")

                prevalence_records.append({
                    "Task": task,
                    "Horizon": hs,
                    "Split": split,
                    "Period": clean_period,
                    "N_Pos": n_pos,
                    "N_Total": n_total,
                    "Prevalence": prev,
                    "Prevalence (%)": f"{prev * 100:.2f}%" if not np.isnan(prev) else "NaN",
                })

    if cache:
        render_curves(cache, outdir, hs)
        render_bars(task, horizon, outdir, hs, csv_summaries)

    return prevalence_records


if __name__ == "__main__":

    # Run the evaluation and visualization pipeline for all tasks and horizons
    all_prevalences = []
    for task in TASKS:
        for horizon in ["combined", *_horizons_for_task(task)]:
            records = pipeline(task, horizon)
            if records:
                all_prevalences.extend(records)

    # Print summary at the very end
    if all_prevalences:
        prev_df = pd.DataFrame(all_prevalences)
        print("\n" + "=" * 80)
        print(">>> TEST SET PREVALENCES (DASHED BASELINE IN PR-AUC PLOTS) <<<")
        print("=" * 80)
        with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 1000):
            print(prev_df.to_string(index=False))
        print("=" * 80 + "\n")
