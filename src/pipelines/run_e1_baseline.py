"""Phase 2 (E1): Real-Only Baseline Classification Pipeline CLI.

Modes:
  - smoke_test: Validates splits, builds/verifies 512x512 letterbox cache (optional),
    reports GPU/CPU availability & memory estimate, runs 2-batch smoke test + Grad-CAM check.
  - train: Trains DenseNet121 on train_unique_images.csv with validation early stopping,
    evaluates val_unique_images.csv, calibrates threshold on val, and runs val Grad-CAM.
    (Leaves test_unique_images.csv completely untouched!)
  - evaluate_test: Loads finalized best_model.pt and locked validation threshold to
    evaluate test_unique_images.csv once and generate test Grad-CAM visualizations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from src.config.e1_config import E1ExperimentConfig
from src.datasets.mammogram_dataset import build_e1_datasets_and_loaders
from src.evaluation.evaluator import evaluate_and_save_split
from src.explainability.gradcam import GradCAM, generate_gradcam_visualizations
from src.models.factory import build_classifier, count_parameters
from src.preprocessing.mammogram_transforms import (
    build_e1_transform,
    compute_train_only_pixel_stats,
    prepare_letterbox_cache,
)
from src.training.trainer import (
    compute_pos_weight_from_train_df,
    estimate_memory_profile,
    run_small_batch_smoke_test,
    train_e1_model,
)
from src.utils.config import PROJECT_ROOT, setup_logger
from src.utils.reproducibility import (
    resolve_device,
    save_environment_snapshot,
    set_global_seed,
)

LOGGER = setup_logger("e1_baseline", "e1_densenet121.log")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="E1 Real-Only Mammography Classification")
    parser.add_argument(
        "--mode",
        choices=("smoke_test", "train", "evaluate_test"),
        default="smoke_test",
        help="Execution stage (smoke_test never starts full training).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="",
        help="Optional YAML config override.",
    )
    parser.add_argument(
        "--prepare-cache",
        action="store_true",
        help="Build deterministic 512x512 lossless PNG cache under data/processed/cache/.",
    )
    parser.add_argument(
        "--verify-decode-all",
        action="store_true",
        help="Verify Pillow decode on every file in the split CSVs before loading.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = (
        E1ExperimentConfig.from_yaml(Path(args.config))
        if args.config
        else E1ExperimentConfig()
    )
    set_global_seed(config.seed)
    device = resolve_device(prefer_gpu=True)

    output_dir = config.resolve_path(config.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    env_info = save_environment_snapshot(output_dir / "environment.json", seed=config.seed)

    # Keep test set completely untouched during smoke_test and train!
    include_test = args.mode == "evaluate_test"
    frames, _datasets, loaders = build_e1_datasets_and_loaders(
        config=config,
        include_test=include_test,
        verify_decode_all=args.verify_decode_all,
    )

    if args.prepare_cache and config.use_letterbox_cache:
        cache_dir = config.resolve_path(config.cache_dir)
        LOGGER.info("Building deterministic %dx%d letterbox cache at %s", config.input_size, config.input_size, cache_dir)
        cache_stats = prepare_letterbox_cache(
            split_dfs=list(frames.values()),
            project_root=PROJECT_ROOT,
            cache_dir=cache_dir,
            target_size=config.input_size,
        )
        LOGGER.info("Cache stats: %s", cache_stats)

    if config.normalization_mode == "train_stats":
        cache_dir = config.resolve_path(config.cache_dir) if config.use_letterbox_cache else None
        stats = compute_train_only_pixel_stats(
            train_df=frames["train"],
            project_root=PROJECT_ROOT,
            input_size=config.input_size,
            cache_dir=cache_dir,
        )
        config.mean = stats["mean"]
        config.std = stats["std"]
        # Rebuild dataloaders with updated training-only stats
        frames, _datasets, loaders = build_e1_datasets_and_loaders(
            config=config,
            include_test=include_test,
            verify_decode_all=False,
        )

    config.save_json(output_dir / "run_config.json")
    config.save_yaml(output_dir / "run_config.yaml")

    model = build_classifier(
        architecture=config.architecture,
        pretrained=config.pretrained,
        dropout_rate=config.dropout_rate,
    )
    total_params, trainable_params = count_parameters(model)
    pos_weight = compute_pos_weight_from_train_df(frames["train"])
    mem_est = estimate_memory_profile(
        model=model,
        input_size=config.input_size,
        batch_size=config.batch_size,
        use_amp=(config.use_amp and device.type == "cuda"),
    )

    LOGGER.info(
        "Hardware=%s | GPU=%s | RAM_free=%.2fGB | Model=%s (%d params) | pos_weight=%.4f",
        device,
        env_info["gpu"].get("device_name", "CPU"),
        env_info["ram_available_gb"],
        config.architecture,
        total_params,
        pos_weight,
    )

    if args.mode == "smoke_test":
        smoke = run_small_batch_smoke_test(
            model=model,
            train_loader=loaders["train"],
            val_loader=loaders["val"],
            device=device,
            pos_weight=pos_weight,
            use_amp=config.use_amp,
            max_batches=2,
        )
        # Verify Grad-CAM forward + backward hook on 1 sample tensor
        sample_x = next(iter(loaders["val"]))[0][:1].to(device)
        cam = GradCAM(model=model, target_layer=model.target_cam_layer)
        try:
            cam_map, cam_prob = cam.generate(sample_x)
        finally:
            cam.remove_hooks()

        report = {
            "environment": env_info,
            "model_params": {"total": total_params, "trainable": trainable_params},
            "train_pos_weight": round(pos_weight, 4),
            "memory_estimate": mem_est,
            "smoke_test": smoke,
            "gradcam_smoke": {
                "heatmap_shape": list(cam_map.shape),
                "heatmap_min": round(float(cam_map.min()), 4),
                "heatmap_max": round(float(cam_map.max()), 4),
                "sample_prob": round(float(cam_prob), 4),
            },
        }
        (output_dir / "smoke_test_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        LOGGER.info("Smoke test PASSED: %s", json.dumps(smoke))
        return

    if args.mode == "train":
        train_summary = train_e1_model(
            model=model,
            train_loader=loaders["train"],
            val_loader=loaders["val"],
            train_df=frames["train"],
            config=config,
            device=device,
            output_dir=output_dir,
            logger=LOGGER,
        )
        # Load best checkpoint for validation evaluation & threshold calibration
        ckpt = torch.load(train_summary["best_checkpoint"], map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device)

        val_summary = evaluate_and_save_split(
            model=model,
            loader=loaders["val"],
            device=device,
            output_dir=output_dir,
            split_name="val",
            threshold=None,
            threshold_strategy=config.threshold_strategy,
            use_amp=config.use_amp,
        )
        val_preds = pd.read_csv(val_summary["predictions_csv"])
        if device.type == "cuda":
            torch.cuda.empty_cache()
        transform = build_e1_transform(
            input_size=config.input_size, mean=config.mean, std=config.std
        )
        cache_dir = config.resolve_path(config.cache_dir) if config.use_letterbox_cache else None
        gradcam_csv = generate_gradcam_visualizations(
            model=model,
            pred_df=val_preds,
            transform=transform,
            device=device,
            output_dir=output_dir,
            split_name="val",
            input_size=config.input_size,
            cache_dir=cache_dir,
            n_per_group=config.gradcam_num_examples_per_group,
        )
        (output_dir / "train_summary.json").write_text(
            json.dumps(
                {
                    "train_summary": train_summary,
                    "val_summary": val_summary,
                    "val_gradcam_csv": str(gradcam_csv),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        LOGGER.info("Training + validation complete. Test set remains untouched.")
        return

    if args.mode == "evaluate_test":
        val_metrics_path = output_dir / "metrics_val.json"
        ckpt_path = output_dir / "checkpoints" / "best_model.pt"
        if not val_metrics_path.is_file() or not ckpt_path.is_file():
            raise FileNotFoundError(
                "Must complete '--mode train' (checkpoint + val threshold) before evaluating test."
            )
        val_info = json.loads(val_metrics_path.read_text(encoding="utf-8"))
        locked_threshold = float(val_info["decision_threshold"])

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device)

        test_summary = evaluate_and_save_split(
            model=model,
            loader=loaders["test"],
            device=device,
            output_dir=output_dir,
            split_name="test",
            threshold=locked_threshold,
            threshold_strategy="locked_from_val",
            use_amp=config.use_amp,
        )
        test_preds = pd.read_csv(test_summary["predictions_csv"])
        if device.type == "cuda":
            torch.cuda.empty_cache()
        transform = build_e1_transform(
            input_size=config.input_size, mean=config.mean, std=config.std
        )
        cache_dir = config.resolve_path(config.cache_dir) if config.use_letterbox_cache else None
        gradcam_csv = generate_gradcam_visualizations(
            model=model,
            pred_df=test_preds,
            transform=transform,
            device=device,
            output_dir=output_dir,
            split_name="test",
            input_size=config.input_size,
            cache_dir=cache_dir,
            n_per_group=config.gradcam_num_examples_per_group,
        )
        LOGGER.info(
            "Final Test Evaluation complete (locked threshold=%.4f): ROC-AUC=%.4f | PR-AUC=%.4f | GradCAM=%s",
            locked_threshold,
            test_summary["metrics_at_chosen_threshold"]["roc_auc"],
            test_summary["metrics_at_chosen_threshold"]["pr_auc"],
            gradcam_csv,
        )


if __name__ == "__main__":
    main()
