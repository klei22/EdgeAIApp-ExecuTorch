"""CSV export and visualization utilities for benchmark results."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt

from .benchmark import BenchmarkResult


@dataclass
class BenchmarkReporter:
    results: List[BenchmarkResult]

    def to_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "prompt",
                    "latency_ms",
                    "throughput_tokens_per_s",
                    "peak_memory_mb",
                    "power_w",
                    "energy_j",
                    "memory_bandwidth_gbps",
                ]
            )
            for result in self.results:
                m = result.metrics
                writer.writerow(
                    [
                        result.prompt,
                        f"{m.latency_ms:.3f}",
                        f"{m.throughput_tokens_per_s:.3f}",
                        f"{m.peak_memory_mb:.3f}" if m.peak_memory_mb is not None else "",
                        f"{m.power_w:.3f}" if m.power_w is not None else "",
                        f"{m.energy_j:.3f}" if m.energy_j is not None else "",
                        f"{m.memory_bandwidth_gbps:.3f}" if m.memory_bandwidth_gbps is not None else "",
                    ]
                )

    def plot(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        prompts = [r.prompt for r in self.results]
        latencies = [r.metrics.latency_ms for r in self.results]
        throughputs = [r.metrics.throughput_tokens_per_s for r in self.results]

        fig, ax1 = plt.subplots(figsize=(10, 6))
        ax2 = ax1.twinx()

        ax1.bar(prompts, latencies, color="tab:blue", alpha=0.7, label="Latency (ms)")
        ax1.set_ylabel("Latency (ms)", color="tab:blue")
        ax1.tick_params(axis="y", labelcolor="tab:blue")

        ax2.plot(prompts, throughputs, color="tab:orange", marker="o", label="Throughput (tokens/s)")
        ax2.set_ylabel("Throughput (tokens/s)", color="tab:orange")
        ax2.tick_params(axis="y", labelcolor="tab:orange")

        ax1.set_xlabel("Prompt")
        ax1.set_title("Inference Benchmark Results")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


__all__ = ["BenchmarkReporter"]
