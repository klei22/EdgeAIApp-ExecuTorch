"""Inference benchmarking and device profiling utilities."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from .config import BenchmarkConfig


@dataclass
class BenchmarkMetrics:
    latency_ms: float
    throughput_tokens_per_s: float
    peak_memory_mb: Optional[float] = None
    power_w: Optional[float] = None
    energy_j: Optional[float] = None
    memory_bandwidth_gbps: Optional[float] = None


class DeviceProfiler:
    """Base interface for device-specific profiling backends."""

    def start(self) -> None:  # pragma: no cover - interface definition
        """Begin profiling on device."""

    def stop(self) -> Dict[str, float]:  # pragma: no cover - interface definition
        """Stop profiling and return collected metrics."""
        return {}


class HostProfiler(DeviceProfiler):
    """Simple profiler measuring host memory usage via torch APIs."""

    def __init__(self) -> None:
        self._enabled = torch.cuda.is_available()
        if self._enabled:
            torch.cuda.reset_peak_memory_stats()

    def start(self) -> None:
        if self._enabled:
            torch.cuda.reset_peak_memory_stats()

    def stop(self) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        if self._enabled:
            metrics["peak_memory_mb"] = torch.cuda.max_memory_allocated() / (1024**2)
        return metrics


@dataclass
class BenchmarkResult:
    prompt: str
    metrics: BenchmarkMetrics


class InferenceBenchmark:
    """Run latency and device profiling for language models."""

    def __init__(self, model: torch.nn.Module, tokenizer, config: BenchmarkConfig, profiler: Optional[DeviceProfiler] = None) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.profiler = profiler or HostProfiler()
        self.device = torch.device(config.device)
        self.model.to(self.device)
        self.model.eval()

    def _tokenize(self, prompt: str) -> torch.Tensor:
        if hasattr(self.tokenizer, "encode"):
            tokens = self.tokenizer.encode(prompt)
        else:
            raise AttributeError("Tokenizer must provide an 'encode' method returning token IDs")
        tensor = torch.tensor(tokens, dtype=torch.long, device=self.device).unsqueeze(0)
        return tensor

    def _generate(self, tokens: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            block_size = getattr(getattr(self.model, "config", None), "block_size", tokens.size(1))
            logits, _ = self.model(tokens[:, -block_size:])
        return logits

    def run(self) -> List[BenchmarkResult]:
        results: List[BenchmarkResult] = []
        for prompt in self.config.prompts:
            tokens = self._tokenize(prompt)

            for _ in range(self.config.warmup_runs):
                self.profiler.start()
                _ = self._generate(tokens)
                self.profiler.stop()

            latencies = []
            metrics_accumulator: Dict[str, List[float]] = {}
            for _ in range(self.config.measure_runs):
                self.profiler.start()
                t0 = time.perf_counter()
                logits = self._generate(tokens)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                latency = (time.perf_counter() - t0) * 1000
                profiler_metrics = self.profiler.stop()
                latencies.append(latency)
                for key, value in profiler_metrics.items():
                    metrics_accumulator.setdefault(key, []).append(value)

            avg_latency = statistics.mean(latencies)
            tokens_generated = logits.size(1)
            throughput = (tokens_generated / (avg_latency / 1000.0)) if avg_latency > 0 else 0.0
            metrics = BenchmarkMetrics(
                latency_ms=avg_latency,
                throughput_tokens_per_s=throughput,
                peak_memory_mb=self._mean_metric(metrics_accumulator, "peak_memory_mb"),
                power_w=self._mean_metric(metrics_accumulator, "power_w"),
                energy_j=self._mean_metric(metrics_accumulator, "energy_j"),
                memory_bandwidth_gbps=self._mean_metric(metrics_accumulator, "memory_bandwidth_gbps"),
            )
            results.append(BenchmarkResult(prompt=prompt, metrics=metrics))
        return results

    @staticmethod
    def _mean_metric(metrics: Dict[str, List[float]], key: str) -> Optional[float]:
        values = metrics.get(key)
        if not values:
            return None
        return statistics.mean(values)


__all__ = ["BenchmarkResult", "BenchmarkMetrics", "InferenceBenchmark", "DeviceProfiler", "HostProfiler"]
