"""Training loop leveraging AdamW and NanoGPT-style batching."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import torch

from .config import ModelConfig, OptimizerConfig, TrainingConfig
from .data import TextDataModule
from .modular_model import GPTModel


@dataclass
class TrainingState:
    model: GPTModel
    optimizer: torch.optim.Optimizer
    iteration: int = 0
    best_val_loss: float = float("inf")


class Trainer:
    """High-level trainer orchestrating model creation and optimization."""

    def __init__(
        self,
        data_module: TextDataModule,
        model_config: ModelConfig,
        training_config: TrainingConfig,
        optimizer_config: OptimizerConfig,
        *,
        autocast_dtype: torch.dtype | None = torch.bfloat16,
    ) -> None:
        self.data_module = data_module
        self.model_config = model_config
        self.training_config = training_config
        self.optimizer_config = optimizer_config
        self.autocast_dtype = autocast_dtype

        torch.manual_seed(training_config.seed)
        device = torch.device(training_config.device)

        self.model = GPTModel(model_config).to(device)
        if training_config.compile and hasattr(torch, "compile"):
            self.model = torch.compile(self.model)  # type: ignore[attr-defined]

        self.optimizer = self.model.configure_optimizers(optimizer_config)
        self.scaler = torch.cuda.amp.GradScaler(enabled=training_config.mixed_precision)
        self.checkpoint_dir = Path(training_config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _estimate_loss(self, eval_iters: int) -> Dict[str, float]:
        out = {}
        self.model.eval()
        with torch.no_grad():
            for split in ["train", "val"]:
                losses = torch.zeros(eval_iters)
                for k in range(eval_iters):
                    X, Y = self.data_module.get_batch(split)
                    _, loss = self.model(X, Y)
                    losses[k] = loss.item()
                out[split] = losses.mean().item()
        self.model.train()
        return out

    def _maybe_log(self, iteration: int, loss: torch.Tensor, elapsed: float) -> None:
        if iteration % self.training_config.log_interval == 0:
            print(f"iter {iteration:04d} | loss {loss.item():.4f} | {elapsed*1000:.1f} ms/iter")

    def _save_checkpoint(self, iteration: int) -> Path:
        path = self.checkpoint_dir / f"model_{iteration:05d}.pt"
        torch.save({"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict()}, path)
        return path

    def train(self) -> TrainingState:
        config = self.training_config
        state = TrainingState(model=self.model, optimizer=self.optimizer)

        for iter_num in range(config.max_iters):
            t0 = time.perf_counter()
            xb, yb = self.data_module.get_batch("train")
            with torch.cuda.amp.autocast(enabled=config.mixed_precision, dtype=self.autocast_dtype):
                _, loss = self.model(xb, yb)
            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            if config.grad_clip is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            elapsed = time.perf_counter() - t0
            self._maybe_log(iter_num, loss, elapsed)

            if iter_num % config.eval_interval == 0 and iter_num > 0:
                losses = self._estimate_loss(config.eval_iters)
                val_loss = losses["val"]
                print(f"eval iter {iter_num:04d} | val loss {val_loss:.4f} | train loss {losses['train']:.4f}")
                if val_loss < state.best_val_loss:
                    state.best_val_loss = val_loss
                    ckpt_path = self._save_checkpoint(iter_num)
                    print(f"best val improved -> checkpoint saved to {ckpt_path}")

            state.iteration = iter_num

        if state.best_val_loss == float("inf"):
            final_losses = self._estimate_loss(config.eval_iters)
            state.best_val_loss = final_losses["val"]

        return state


__all__ = ["Trainer", "TrainingState"]
