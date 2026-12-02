import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import gc
import json
import random
import shutil
import numpy as np
import torch
import wandb
import yaml
from transformers import Trainer, TrainingArguments, EarlyStoppingCallback
from src.utils import apply_config_overrides
from src.data.patient_dataset import load_hf_data_and_metadata
from src.model.model_utils import GradientClippingGuard
from src.model.patient_embedder import PatientEmbeddingModelFactory
from src.model.patient_embedder import PatientDataCollatorForMaskedLanguageModelling
from src.evaluation.evaluate_models import (
    DiscriminativeEmbeddingEvaluatorForMaskedLanguageModelling as CustomEvaluator,
    preprocess_logits_for_mlm_metrics,
)
from scripts.script_utils import format_pretrain_run_id

class GuardedMLMTrainer(GradientClippingGuard, Trainer):
    """Trainer with gradient clipping diagnostics + non-finite gradient guard."""


def parse_args():
    parser = argparse.ArgumentParser(description="Pre-train patient sequence model via Masked Language Modeling.")
    parser.add_argument("--config", "-c", type=str, default="configs/discriminative_training.yaml")
    parser.add_argument("--split", "--data-split-type", dest="split", type=str, default=None,
                        help="Override data_split_type (e.g. random_split, temporal_split, center_split).")
    parser.add_argument("--silent", "-s", action="store_true", help="Disable wandb logging.")
    parser.add_argument("--overrides", "-o", action="append", default=[], help="Overrides config (JSON string or key=value).")
    return parser.parse_args()


def main():
    """
    Pre-train an encoder-like model using masked language modelling
    """
    cli_args = parse_args()
    with open(cli_args.config, 'r') as f:
        cfg = yaml.safe_load(f)
    if cli_args.split:
        cfg["data_split_type"] = cli_args.split
    cfg = apply_config_overrides(cfg, cli_args.overrides)

    # Load whole patient dataset (all sequences) for masked language modelling
    # and associated entity-attribute-value vocabulary (required for encoding)
    time_mapping = cfg["data_collator"]["time_mapping"]
    eav_mappings = cfg["data_collator"]["eav_mappings"]
    use_static_cond = bool(cfg.get("model", {}).get("embedding_layer_config", {}).get("use_static_conditioning", False))
    data_dir = Path(cfg["data_dir"]) / cfg["data_split_type"]
    dataset, _, vocab = load_hf_data_and_metadata(
        data_dir=data_dir,
        fup_train=None,  # look for folder 'fup_None'
        fup_valid=None,  # look for folder 'fup_None'
        time_mapping=time_mapping,
        eav_mappings=eav_mappings,
        separate_static=use_static_cond,
    )
    dataset = {k: v.add_column("split", [k] * len(v)) for k, v in dataset.items()}

    # Initialize custom patient embedding model for masked language modelling
    cfg["model"]["task"] = "masked"
    cfg["model"]["config_args"]["vocab_size"] = len(vocab)
    cfg["model"]["embedding_layer_config"]["vocab_size"] = len(vocab)
    cfg["model"]["embedding_layer_config"]["time_mapping"] = time_mapping
    cfg["model"]["embedding_layer_config"]["eav_mappings"] = eav_mappings
    model = PatientEmbeddingModelFactory.create_from_backbone(**cfg["model"])

    # Use custom data collator for t-EAV formatted patient loading
    collator_cfg = dict(cfg["data_collator"])
    collator_cfg.setdefault(
        "use_numerical_embedding",
        cfg["model"]["embedding_layer_config"].get("use_numerical_embedding", True),
    )
    data_collator = PatientDataCollatorForMaskedLanguageModelling(
        **collator_cfg,
        max_position_embeddings=model.config.max_position_embeddings,
    )

    # Evaluation pipelines
    patience = cfg["pretrainer"].pop("early_stopping_patience", 10)
    callbacks = [EarlyStoppingCallback(early_stopping_patience=patience)]
    evaluator = CustomEvaluator(do_clustering=cfg.get("do_clustering", True))

    # Training arguments, with the correct output directory
    run_id = format_pretrain_run_id(cfg)
    pt_cfg = cfg["pretrainer"].copy()
    result_dir = Path(cfg["result_dir"]) / cfg["data_split_type"]
    pt_cfg["output_dir"] = str(result_dir / run_id / "pretraining")
    if cli_args.silent:
        pt_cfg["report_to"] = "none"
    if not torch.cuda.is_available():
        pt_cfg["bf16"] = False
        pt_cfg["fp16"] = False
        pt_cfg["use_cpu"] = True
    pt_args = TrainingArguments(**pt_cfg)

    # Re-initialize a wandb run within the same workspace
    use_wandb = (not cli_args.silent) and (cfg.get("pretrainer", {}).get("report_to") == "wandb")
    if use_wandb:
        workspace = Path(__file__).stem
        wandb.init(project=workspace, name=run_id, config=cfg)

    # Trainer (standard HuggingFace, plus gradient clipping diagnostics)
    trainer = GuardedMLMTrainer(
        model=model,
        args=pt_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        compute_metrics=evaluator,
        preprocess_logits_for_metrics=preprocess_logits_for_mlm_metrics,
        callbacks=callbacks,
    )

    # Pre-train the model and reset wandb for the next run
    for old_ckpt in Path(pt_cfg["output_dir"]).glob("checkpoint-*"):
        shutil.rmtree(old_ckpt, ignore_errors=True)
    train_out = trainer.train()  # best model saved automatically

    # Standardized post-training validation evaluation on reference masking rules (e00-a15-v60, fixed seed)
    # so Optuna trials with different training masking probabilities are evaluated on the exact same mask.
    ref_collator_cfg = dict(collator_cfg)
    ref_collator_cfg["mlm_masking_rules"] = {"entity_id": 0.00, "attribute_id": 0.15, "value_id": 0.60}
    ref_collator_cfg["mlm_label_keys"] = ["entity_id", "attribute_id", "value_id"]
    ref_collator = PatientDataCollatorForMaskedLanguageModelling(
        **ref_collator_cfg,
        max_position_embeddings=model.config.max_position_embeddings,
    )
    trainer.remove_callback(EarlyStoppingCallback)
    trainer.data_collator = ref_collator
    random.seed(1234)
    torch.manual_seed(1234)
    np.random.seed(1234)
    ref_metrics = trainer.evaluate(eval_dataset=dataset["validation"], metric_key_prefix="ref_eval")
    ref_metrics["train_runtime"] = float(getattr(train_out, "metrics", {}).get("train_runtime", 0.0))
    ref_metrics["total_params"] = int(sum(p.numel() for p in model.parameters()))
    ref_metrics["trainable_params"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    ref_metrics["num_hidden_layers"] = int(getattr(model.config, "num_hidden_layers", -1))
    ref_metrics["hidden_size"] = int(getattr(model.config, "hidden_size", -1))
    ref_metrics["intermediate_size"] = int(getattr(model.config, "intermediate_size", -1))
    ref_metrics["num_attention_heads"] = int(getattr(model.config, "num_attention_heads", -1))
    ref_metrics["best_model_checkpoint"] = getattr(trainer.state, "best_model_checkpoint", None)
    with open(Path(pt_cfg["output_dir"]) / "pretraining_results.json", "w") as f:
        json.dump({k: float(v) if isinstance(v, np.floating) else (int(v) if isinstance(v, np.integer) else v) for k, v in ref_metrics.items()}, f, indent=2)

    # Reset wandb and clean up memory for the next run
    if use_wandb:
        wandb.finish()
    del dataset, model, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
