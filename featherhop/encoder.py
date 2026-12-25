"""The frozen BGE-M3 encoder. It builds the index and the hop-1 query vector q0, and is never trained."""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

MODEL_ID = "BAAI/bge-m3"


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_dtype(device: torch.device) -> torch.dtype:
    """bf16 on Ampere and newer, fp16 on older GPUs such as the T4, fp32 on CPU."""
    if device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def load_backbone(model_id: str, device: torch.device):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    backbone = AutoModel.from_pretrained(model_id, dtype=compute_dtype(device)).to(device)
    return backbone, tokenizer


def passage_text(passage: dict) -> str:
    """The exact string that is embedded for a passage and re-read by the adapter."""
    return f"{passage['title']}: {passage['text']}" if passage.get("title") else passage["text"]


class FrozenEncoder:
    def __init__(self, backbone, tokenizer, max_len_query: int = 64, max_len_doc: int = 256):
        self.backbone = backbone.requires_grad_(False).eval()
        self.tokenizer = tokenizer
        self.max_len_query = max_len_query
        self.max_len_doc = max_len_doc

    @classmethod
    def from_pretrained(cls, model_id: str = MODEL_ID, device: torch.device | None = None) -> "FrozenEncoder":
        return cls(*load_backbone(model_id, device or default_device()))

    @property
    def device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    @torch.no_grad()
    def _encode(self, texts: Sequence[str], max_len: int, batch_size: int) -> Tensor:
        """CLS-pooled, L2-normalised fp32 vectors, returned in input order."""
        texts = list(texts)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
        out = torch.empty(len(texts), self.backbone.config.hidden_size, device=self.device)
        for start in range(0, len(texts), batch_size):
            idx = order[start : start + batch_size]
            tokens = self.tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                                    max_length=max_len, return_tensors="pt").to(self.device)
            hidden = self.backbone(**tokens).last_hidden_state
            out[torch.tensor(idx, device=self.device)] = F.normalize(hidden[:, 0].float(), dim=-1)
        return out

    def encode_queries(self, texts: Sequence[str], batch_size: int = 64) -> Tensor:
        return self._encode(texts, self.max_len_query, batch_size)

    def encode_passages(self, texts: Sequence[str], batch_size: int = 64) -> Tensor:
        return self._encode(texts, self.max_len_doc, batch_size)
