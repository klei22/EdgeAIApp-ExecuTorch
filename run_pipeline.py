"""Unified CLI for training, hyperparameter search, and benchmarking."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any, Dict

import torch

from python.edgeai_pipeline import (
    BenchmarkConfig,
    BenchmarkReporter,
    GridSearchRunner,
    GridSearchSpace,
    HostProfiler,
    ModelConfig,
    OptimizerConfig,
    TextDataModule,
    Trainer,
    TrainingConfig,
)
from python.edgeai_pipeline.benchmark import DeviceProfiler, InferenceBenchmark
from python.edgeai_pipeline.modular_model import GPTModel


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Run a single training job")
    train.add_argument("--data", type=Path, required=True, help="Path to training text file")
    train.add_argument("--config", type=Path, help="Optional JSON overrides")

    search = subparsers.add_parser("grid-search", help="Run grid search over hyperparameters")
    search.add_argument("--data", type=Path, required=True)
    search.add_argument("--config", type=Path, help="Optional JSON overrides")
    search.add_argument("--grid", type=Path, required=True, help="Grid search definition JSON")

    bench = subparsers.add_parser("benchmark", help="Benchmark inference and export reports")
    bench.add_argument("--checkpoint", type=Path, required=True, help="Model checkpoint path")
    bench.add_argument("--tokenizer", type=Path, required=True, help="Tokenizer JSON file")
    bench.add_argument("--config", type=Path, required=True, help="Benchmark config JSON")

    return parser


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_data_module(args_config: Dict[str, Any], data_path: Path) -> TextDataModule:
    training_cfg = TrainingConfig(**args_config.get("training", {}))
    device = training_cfg.device
    return TextDataModule(
        data_path,
        block_size=training_cfg.block_size,
        batch_size=training_cfg.batch_size,
        device=device,
    )


def build_model_config(data_module: TextDataModule, overrides: Dict[str, Any]) -> ModelConfig:
    return data_module.to_model_config(
        n_layer=overrides.get("n_layer", 6),
        n_head=overrides.get("n_head", 6),
        n_embd=overrides.get("n_embd", 384),
        dropout=overrides.get("dropout", 0.0),
        bias=overrides.get("bias", False),
    )


def run_train(args: argparse.Namespace) -> None:
    overrides = load_json(args.config) if args.config else {}
    training_cfg = TrainingConfig(**overrides.get("training", {}))
    optimizer_cfg = OptimizerConfig(**overrides.get("optimizer", {}))

    data_module = TextDataModule(
        args.data,
        block_size=training_cfg.block_size,
        batch_size=training_cfg.batch_size,
        device=training_cfg.device,
    )
    model_config = build_model_config(data_module, overrides.get("model", {}))

    trainer = Trainer(data_module, model_config, training_cfg, optimizer_cfg)
    trainer.train()


def run_grid_search(args: argparse.Namespace) -> None:
    overrides = load_json(args.config) if args.config else {}
    training_cfg = TrainingConfig(**overrides.get("training", {}))
    optimizer_cfg = OptimizerConfig(**overrides.get("optimizer", {}))
    model_overrides = overrides.get("model", {})

    grid_dict = load_json(args.grid)
    search_space = GridSearchSpace(parameters=grid_dict.get("parameters", {}), max_trials=grid_dict.get("max_trials"))

    data_module = TextDataModule(
        args.data,
        block_size=training_cfg.block_size,
        batch_size=training_cfg.batch_size,
        device=training_cfg.device,
    )
    model_config = build_model_config(data_module, model_overrides)

    runner = GridSearchRunner(data_module, model_config, training_cfg, optimizer_cfg, search_space)
    best_result, results = runner.run()
    print("\nBest hyperparameters:", best_result.params)
    print("Best validation loss:", best_result.val_loss)


def run_benchmark(args: argparse.Namespace) -> None:
    config = BenchmarkConfig(**load_json(args.config))
    config.ensure_output_dir()

    tokenizer = _load_tokenizer_module(args.tokenizer)
    vocab_size = len(tokenizer.get("model", {}).get("vocab", []))

    overrides = config.model_overrides
    model_config = ModelConfig(
        vocab_size=vocab_size,
        block_size=int(overrides.get("block_size", 256)),
        n_layer=int(overrides.get("n_layer", 6)),
        n_head=int(overrides.get("n_head", 6)),
        n_embd=int(overrides.get("n_embd", 384)),
        dropout=float(overrides.get("dropout", 0.0)),
        bias=bool(overrides.get("bias", False)),
        block_type=str(overrides.get("block_type", "gpt_block")),
    )
    model = GPTModel(model_config)
    checkpoint = torch.load(args.checkpoint, map_location=config.device)
    state = checkpoint.get("model", checkpoint)
    model.load_state_dict(state)
    profiler = _resolve_profiler(config.profiler)
    benchmark = InferenceBenchmark(model, _TokenizerWrapper(tokenizer), config, profiler)
    results = benchmark.run()

    reporter = BenchmarkReporter(results)
    csv_path = config.output_dir / config.csv_name
    chart_path = config.output_dir / config.chart_name
    reporter.to_csv(csv_path)
    reporter.plot(chart_path)
    print(f"Benchmark results saved to {csv_path} and {chart_path}")


class _TokenizerWrapper:
    def __init__(self, tokenizer_dict: Dict[str, Any]) -> None:
        self.tokenizer_dict = tokenizer_dict
        vocab = tokenizer_dict.get("model", {}).get("vocab", {})
        self._stoi = {token: idx for token, idx in vocab.items()} if isinstance(vocab, dict) else {}

    def encode(self, text: str) -> list[int]:
        if not self._stoi:
            raise ValueError("Tokenizer JSON must include a 'model.vocab' mapping")
        return [self._stoi.get(ch, 0) for ch in text]


def _load_tokenizer_module(path: Path) -> Dict[str, Any]:
    return load_json(path)


def _resolve_profiler(name: str | None) -> DeviceProfiler:
    if not name:
        return HostProfiler()
    module_name, _, class_name = name.rpartition(":")
    if not module_name:
        module_name, class_name = name.rsplit(".", 1)
    module = importlib.import_module(module_name)
    profiler_cls = getattr(module, class_name)
    if not issubclass(profiler_cls, DeviceProfiler):
        raise TypeError(f"Profiler {name} must inherit from DeviceProfiler")
    return profiler_cls()


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    if args.command == "train":
        run_train(args)
    elif args.command == "grid-search":
        run_grid_search(args)
    elif args.command == "benchmark":
        run_benchmark(args)
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unknown command {args.command}")


if __name__ == "__main__":
    main()
