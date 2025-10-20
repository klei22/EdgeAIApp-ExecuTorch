"""Grid-search utilities for training configurations."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Tuple

from .config import GridSearchSpace, ModelConfig, OptimizerConfig, TrainingConfig, with_overrides
from .data import TextDataModule
from .training import Trainer, TrainingState


@dataclass
class GridSearchResult:
    params: Dict[str, object]
    state: TrainingState
    val_loss: float


class GridSearchRunner:
    """Execute a simple Cartesian grid search over training hyperparameters."""

    def __init__(
        self,
        data_module: TextDataModule,
        model_config: ModelConfig,
        base_training_config: TrainingConfig,
        optimizer_config: OptimizerConfig,
        space: GridSearchSpace,
    ) -> None:
        self.data_module = data_module
        self.model_config = model_config
        self.base_training_config = base_training_config
        self.optimizer_config = optimizer_config
        self.space = space

    def _iter_parameter_sets(self) -> Iterable[Dict[str, object]]:
        keys = list(self.space.parameters.keys())
        for values in itertools.product(*(self.space.parameters[k] for k in keys)):
            yield dict(zip(keys, values))

    def run(self) -> Tuple[GridSearchResult, List[GridSearchResult]]:
        results: List[GridSearchResult] = []
        best_result: GridSearchResult | None = None
        for trial_idx, params in enumerate(self._iter_parameter_sets()):
            if self.space.max_trials is not None and trial_idx >= self.space.max_trials:
                break
            print(f"\n=== Trial {trial_idx + 1} / {self.space.max_trials or '∞'} ===")
            print("Overrides:", params)
            training_overrides = {
                key.split(".", 1)[1]: value
                for key, value in params.items()
                if key.startswith("training.")
            }
            optimizer_overrides = {
                key.split(".", 1)[1]: value
                for key, value in params.items()
                if key.startswith("optimizer.")
            }
            unused = [key for key in params if key.split(".", 1)[0] not in {"training", "optimizer"}]
            if unused:
                raise ValueError(
                    "Grid search parameters must be prefixed with 'training.' or 'optimizer.'; "
                    f"received: {unused}"
                )

            training_config = with_overrides(self.base_training_config, training_overrides)
            optimizer_config = replace(self.optimizer_config, **optimizer_overrides)

            trainer = Trainer(
                self.data_module,
                self.model_config,
                training_config,
                optimizer_config,
            )
            state = trainer.train()
            val_loss = state.best_val_loss
            result = GridSearchResult(params=params, state=state, val_loss=val_loss)
            results.append(result)
            if best_result is None or val_loss < best_result.val_loss:
                best_result = result
        if best_result is None:
            raise RuntimeError("Grid search produced no results")
        return best_result, results


__all__ = ["GridSearchRunner", "GridSearchResult"]
