#!/usr/bin/env python
"""
MiniMol Pre-training Script

This script trains a MiniMol model from scratch using custom pre-training data.
The data should be in CSV or Parquet format with SMILES strings and multiple label columns.

Usage:
    python pretrain.py --config configs/pretrain_config.yaml

Example data format (CSV):
    SMILES,label1,label2,label3
    CCO,0.5,1.2,0.3
    c1ccccc1,0.1,0.8,0.5
    ...
"""

import argparse
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, Any

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
import hydra
from omegaconf import OmegaConf

# Graphium imports
from graphium.config._loader import (
    load_accelerator,
    load_architecture,
    load_datamodule,
    load_metrics,
    load_predictor,
    load_trainer,
)
from graphium.utils.safe_run import SafeRun


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Pre-train MiniMol on custom molecular data")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the configuration YAML file"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from"
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Override experiment name (default: from config)"
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Use Weights & Biases for logging (requires wandb login)"
    )
    parser.add_argument(
        "--gpus",
        type=int,
        default=None,
        help="Number of GPUs to use (default: auto-detect)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (default: from config)"
    )
    return parser.parse_args()


def setup_logging(cfg: Dict[str, Any], use_wandb: bool = False):
    """Setup logging with TensorBoard and optionally W&B."""
    loggers = []

    # TensorBoard logger (always enabled)
    log_dir = cfg.get("trainer", {}).get("logger", {}).get("save_dir", "logs/")
    project_name = cfg.get("trainer", {}).get("logger", {}).get("project", "minimol_pretrain")
    experiment_name = cfg.get("trainer", {}).get("logger", {}).get("name", "experiment")

    tb_logger = TensorBoardLogger(
        save_dir=log_dir,
        name=project_name,
        version=experiment_name
    )
    loggers.append(tb_logger)

    # W&B logger (optional)
    if use_wandb:
        try:
            wandb_logger = WandbLogger(
                project=project_name,
                name=experiment_name,
                save_dir=log_dir
            )
            loggers.append(wandb_logger)
            print("✓ Weights & Biases logging enabled")
        except Exception as e:
            warnings.warn(f"Failed to initialize W&B logger: {e}. Continuing with TensorBoard only.")

    return loggers


def setup_callbacks(cfg: Dict[str, Any]):
    """Setup training callbacks."""
    callbacks = []

    # Model checkpoint callback
    ckpt_config = cfg.get("trainer", {}).get("model_checkpoint", {})
    checkpoint_callback = ModelCheckpoint(
        dirpath=ckpt_config.get("dirpath", "./models_checkpoints/"),
        filename=ckpt_config.get("filename", "minimol"),
        monitor=ckpt_config.get("monitor", "loss/val"),
        mode=ckpt_config.get("mode", "min"),
        save_top_k=ckpt_config.get("save_top_k", 1),
        save_last=ckpt_config.get("save_last", True),
        verbose=True
    )
    callbacks.append(checkpoint_callback)

    # Learning rate monitor
    lr_monitor = LearningRateMonitor(logging_interval='step')
    callbacks.append(lr_monitor)

    return callbacks


def validate_data_config(cfg: Dict[str, Any]):
    """Validate that data configuration is correct."""
    datamodule_cfg = cfg.get("datamodule", {})
    task_specific_args = datamodule_cfg.get("args", {}).get("task_specific_args", {})

    if not task_specific_args:
        raise ValueError(
            "No tasks specified in config. Please add at least one dataset "
            "under datamodule.args.task_specific_args"
        )

    # Validate each task
    for task_name, task_cfg in task_specific_args.items():
        if "df_path" not in task_cfg and "df" not in task_cfg:
            raise ValueError(f"Task '{task_name}' must specify either 'df_path' or 'df'")

        if "smiles_col" not in task_cfg:
            raise ValueError(f"Task '{task_name}' must specify 'smiles_col'")

        if "label_cols" not in task_cfg:
            raise ValueError(f"Task '{task_name}' must specify 'label_cols'")

        # Check if file exists
        df_path = task_cfg.get("df_path")
        if df_path and not df_path.startswith("http"):
            if not os.path.exists(df_path):
                raise FileNotFoundError(
                    f"Data file not found for task '{task_name}': {df_path}\n"
                    f"Please ensure the path is correct or use an absolute path."
                )

    print(f"✓ Validated {len(task_specific_args)} task(s) in configuration")


def main():
    """Main training function."""
    args = parse_args()

    # Load configuration
    print(f"\n{'='*60}")
    print(f"MiniMol Pre-training")
    print(f"{'='*60}\n")
    print(f"Loading configuration from: {args.config}")

    # Initialize Hydra with the config directory
    config_path = Path(args.config).parent
    config_name = Path(args.config).stem

    with hydra.initialize_config_dir(config_dir=str(config_path.absolute()), version_base=None):
        cfg = hydra.compose(config_name=config_name)
        cfg = OmegaConf.to_container(cfg, resolve=True)

    # Override config with command line args
    if args.name:
        cfg["constants"]["name"] = args.name
        cfg["trainer"]["logger"]["name"] = args.name

    if args.seed is not None:
        cfg["constants"]["seed"] = args.seed
        cfg["predictor"]["random_seed"] = args.seed
        cfg["trainer"]["seed"] = args.seed

    if args.gpus is not None:
        cfg["accelerator"]["type"] = "gpu" if args.gpus > 0 else "cpu"

    # Set random seeds for reproducibility
    seed = cfg["constants"]["seed"]
    pl.seed_everything(seed, workers=True)
    print(f"✓ Random seed set to: {seed}")

    # Validate data configuration
    validate_data_config(cfg)

    # Load accelerator configuration
    cfg, accelerator_type = load_accelerator(cfg)
    print(f"✓ Using accelerator: {accelerator_type}")

    # Load datamodule
    print("\nLoading data module...")
    datamodule = load_datamodule(cfg, accelerator_type)
    print(f"✓ Data module loaded: {type(datamodule).__name__}")

    # Print dataset statistics
    print("\nDataset Statistics:")
    for task_name in datamodule.task_specific_args.keys():
        print(f"  - {task_name}")

    # Load model architecture
    print("\nBuilding model architecture...")
    model_class, model_kwargs = load_architecture(
        cfg,
        in_dims=datamodule.in_dims
    )
    print(f"✓ Architecture loaded: {model_class.__name__}")

    # Load metrics
    metrics = load_metrics(cfg)
    print(f"✓ Metrics configured for {len(metrics)} tasks")

    # Load predictor (Lightning module)
    print("\nInitializing predictor...")
    predictor = load_predictor(
        config=cfg,
        model_class=model_class,
        model_kwargs=model_kwargs,
        metrics=metrics,
        task_norms=datamodule.get_task_norms(),
        accelerator_type=accelerator_type,
        featurization=datamodule.featurization,
        task_levels=datamodule.task_levels
    )

    # Count parameters
    total_params = sum(p.numel() for p in predictor.parameters())
    trainable_params = sum(p.numel() for p in predictor.parameters() if p.requires_grad)
    print(f"✓ Model parameters:")
    print(f"  - Total: {total_params:,}")
    print(f"  - Trainable: {trainable_params:,}")

    # Setup logging and callbacks
    loggers = setup_logging(cfg, use_wandb=args.wandb)
    callbacks = setup_callbacks(cfg)

    # Create trainer
    print("\nInitializing trainer...")
    trainer_config = cfg.get("trainer", {}).get("trainer", {})

    trainer = pl.Trainer(
        max_epochs=trainer_config.get("max_epochs", 100),
        min_epochs=trainer_config.get("min_epochs", 1),
        accelerator=accelerator_type,
        devices="auto" if args.gpus is None else args.gpus,
        logger=loggers,
        callbacks=callbacks,
        check_val_every_n_epoch=trainer_config.get("check_val_every_n_epoch", 1),
        deterministic=True,
        enable_progress_bar=True,
        log_every_n_steps=50,
    )

    print(f"✓ Trainer configured:")
    print(f"  - Max epochs: {trainer.max_epochs}")
    print(f"  - Devices: {trainer.num_devices}")
    print(f"  - Validation frequency: every {trainer.check_val_every_n_epoch} epoch(s)")

    # Start training
    print(f"\n{'='*60}")
    print(f"Starting training...")
    print(f"{'='*60}\n")

    try:
        trainer.fit(
            predictor,
            datamodule=datamodule,
            ckpt_path=args.resume
        )

        print(f"\n{'='*60}")
        print(f"Training completed successfully!")
        print(f"{'='*60}\n")

        # Print best checkpoint info
        if callbacks[0].best_model_path:
            print(f"Best model saved to: {callbacks[0].best_model_path}")
            print(f"Best validation {callbacks[0].monitor}: {callbacks[0].best_model_score:.4f}")

        # Save final model in MiniMol format
        save_dir = Path(cfg["trainer"]["model_checkpoint"]["dirpath"])
        final_ckpt_dir = save_dir / "final_checkpoint"
        final_ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Save state dict
        torch.save(
            predictor.model.state_dict(),
            final_ckpt_dir / "state_dict.pth"
        )

        # Save config
        OmegaConf.save(
            OmegaConf.create(cfg),
            final_ckpt_dir / "config.yaml"
        )

        print(f"\nFinal checkpoint saved to: {final_ckpt_dir}")
        print(f"  - state_dict.pth")
        print(f"  - config.yaml")
        print(f"\nYou can now use this checkpoint for inference or fine-tuning!")

    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nTraining failed with error: {e}")
        raise


if __name__ == "__main__":
    # Use SafeRun to handle errors gracefully
    with SafeRun(name="MiniMol Pre-training", raise_error=True):
        main()
