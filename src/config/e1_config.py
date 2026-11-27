"""Configuration dataclass and serialization helpers for E1 Real-Only Baseline."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.utils.config import PROCESSED_DIR, PROJECT_ROOT, RANDOM_SEED, SPLITS_DIR


@dataclass
class E1ExperimentConfig:
    """Reproducible configuration for E1 real-only mammography binary classification."""

    experiment_name: str = "e1_densenet121_real_only"
    architecture: str = "densenet121"
    pretrained: bool = True
    dropout_rate: float = 0.2

    # Dataset paths (strictly deduplicated unique-image splits)
    train_split_path: str = str(
        (SPLITS_DIR / "train_unique_images.csv").relative_to(PROJECT_ROOT).as_posix()
    )
    val_split_path: str = str(
        (SPLITS_DIR / "val_unique_images.csv").relative_to(PROJECT_ROOT).as_posix()
    )
    test_split_path: str = str(
        (SPLITS_DIR / "test_unique_images.csv").relative_to(PROJECT_ROOT).as_posix()
    )
    use_letterbox_cache: bool = True
    cache_dir: str = str(
        (PROCESSED_DIR / "cache" / "letterbox_512").relative_to(PROJECT_ROOT).as_posix()
    )

    # Preprocessing
    input_size: int = 512
    normalization_mode: str = "imagenet"  # "imagenet" or "train_stats"
    mean: list[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: list[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])

    # Training & optimization (tuned safely for 4GB Laptop GPU + constrained system RAM)
    batch_size: int = 4
    grad_accum_steps: int = 4
    num_epochs: int = 20
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    scheduler_type: str = "cosine"
    early_stopping_patience: int = 5
    early_stopping_metric: str = "roc_auc"
    use_pos_weight: bool = True
    use_amp: bool = True
    num_workers: int = 0
    pin_memory: bool = False

    # Evaluation & Explainability
    threshold_strategy: str = "youden_j"  # selected strictly on validation set
    fixed_default_threshold: float = 0.5
    gradcam_num_examples_per_group: int = 4

    # Reproducibility & output paths
    seed: int = RANDOM_SEED
    results_dir: str = "results/e1_densenet121"

    def resolve_path(self, rel_or_abs: str) -> Path:
        """Resolve a project-relative or absolute path."""
        p = Path(rel_or_abs)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def to_dict(self) -> dict[str, Any]:
        """Convert config to plain dictionary."""
        return asdict(self)

    def save_json(self, path: Path) -> None:
        """Persist configuration as formatted JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def save_yaml(self, path: Path) -> None:
        """Persist configuration as YAML."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")

    @classmethod
    def from_yaml(cls, path: Path) -> "E1ExperimentConfig":
        """Load configuration from a YAML file."""
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(**raw)
