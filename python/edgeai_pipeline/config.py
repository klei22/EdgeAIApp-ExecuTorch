"""Configuration dataclasses for modular model training and benchmarking."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional


@dataclass
class ModelConfig:
    """Configuration describing a GPT-style language model."""

    vocab_size: int
    block_size: int
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0
    bias: bool = False
    block_type: str = "gpt_block"


@dataclass
class OptimizerConfig:
    """Configuration for the AdamW optimizer."""

    learning_rate: float = 3e-4
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.1
    eps: float = 1e-8


@dataclass
class TrainingConfig:
    """Training hyperparameters."""

    max_iters: int = 200
    eval_interval: int = 50
    eval_iters: int = 100
    batch_size: int = 12
    block_size: int = 256
    grad_clip: Optional[float] = 1.0
    device: str = "cpu"
    compile: bool = False
    seed: int = 1337
    mixed_precision: bool = False
    log_interval: int = 10
    checkpoint_dir: Path = Path("checkpoints")


@dataclass
class GridSearchSpace:
    """Grid search specification mapping parameter names to candidate values."""

    parameters: Dict[str, Iterable]
    max_trials: Optional[int] = None


@dataclass
class BenchmarkConfig:
    """Configuration for inference benchmarking."""

    prompts: List[str]
    warmup_runs: int = 5
    measure_runs: int = 20
    batch_size: int = 1
    device: str = "cpu"
    profiler: Optional[str] = None
    output_dir: Path = Path("reports")
    csv_name: str = "benchmark_results.csv"
    chart_name: str = "benchmark_results.png"
    model_overrides: Dict[str, object] = field(default_factory=dict)

    def ensure_output_dir(self) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return self.output_dir


def with_overrides(config: TrainingConfig, overrides: Dict[str, object]) -> TrainingConfig:
    """Return a new TrainingConfig with a subset of attributes replaced."""

    return replace(config, **overrides)


__all__ = [
    "ModelConfig",
    "OptimizerConfig",
    "TrainingConfig",
    "GridSearchSpace",
    "BenchmarkConfig",
    "with_overrides",
]
