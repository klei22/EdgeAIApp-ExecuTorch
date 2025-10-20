"""Dataset utilities for character-level language modeling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import torch


@dataclass
class Vocabulary:
    stoi: Dict[str, int]
    itos: Dict[int, str]

    @classmethod
    def from_text(cls, text: str) -> "Vocabulary":
        chars = sorted(set(text))
        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = {i: ch for ch, i in stoi.items()}
        return cls(stoi=stoi, itos=itos)

    @property
    def size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str) -> torch.Tensor:
        return torch.tensor([self.stoi[ch] for ch in text], dtype=torch.long)

    def decode(self, ids: torch.Tensor) -> str:
        return "".join(self.itos[int(i)] for i in ids)


class TextDataModule:
    """Minimal text datamodule following NanoGPT batching conventions."""

    def __init__(self, data_path: Path, block_size: int, batch_size: int, *, device: str = "cpu") -> None:
        self.data_path = Path(data_path)
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = torch.device(device)

        raw_text = self.data_path.read_text(encoding="utf-8")
        self.vocab = Vocabulary.from_text(raw_text)
        data = self.vocab.encode(raw_text)

        n = int(0.9 * len(data))
        self.train_data = data[:n]
        self.val_data = data[n:]

    def get_batch(self, split: str) -> Tuple[torch.Tensor, torch.Tensor]:
        data = self.train_data if split == "train" else self.val_data
        ix = torch.randint(len(data) - self.block_size, (self.batch_size,))
        x = torch.stack([data[i : i + self.block_size] for i in ix]).to(self.device)
        y = torch.stack([data[i + 1 : i + 1 + self.block_size] for i in ix]).to(self.device)
        return x, y

    def to_model_config(self, *, n_layer: int, n_head: int, n_embd: int, dropout: float, bias: bool) -> "ModelConfig":
        from .config import ModelConfig

        return ModelConfig(
            vocab_size=self.vocab.size,
            block_size=self.block_size,
            n_layer=n_layer,
            n_head=n_head,
            n_embd=n_embd,
            dropout=dropout,
            bias=bias,
        )


__all__ = ["TextDataModule", "Vocabulary"]
