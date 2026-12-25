"""FeatherHop: one shared frozen stem, K LoRA branches, one query vector per branch.

    [question ; passages read so far]
        -> layers 0..11   frozen, run once, no gradient
        -> layers 12..23  K parallel LoRA branches over the same frozen weights
        -> K unit query vectors, scored against a frozen single-vector index with max over branches

The question and the evidence share one sequence from layer 0, so they interact at every layer.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from featherhop.encoder import MODEL_ID, default_device, load_backbone

LORA_TARGETS = ("query", "key", "value", "attention.output.dense")


def join_history(question: str, passages: Sequence[str]) -> str:
    """Newest passage first, so truncation drops the oldest evidence."""
    return " [SEP] ".join([question, *reversed(passages)])


class BranchedLoRALinear(nn.Module):
    """K LoRA adapters around one frozen linear layer.

    Input is [K * B, L, D]; branch m owns rows m*B .. (m+1)*B.
    """

    def __init__(self, base: nn.Linear, n_heads: int, r: int, alpha: float, dropout: float, init_b_std: float):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.n_heads = n_heads
        self.scaling = alpha / r
        self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(n_heads, r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(n_heads, base.out_features, r))
        for a in self.lora_A:
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        if n_heads > 1 and init_b_std > 0:
            nn.init.normal_(self.lora_B, std=init_b_std)  # breaks the symmetry between branches

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        per_branch = self.drop(x).reshape(self.n_heads, -1, self.base.in_features)
        low = torch.bmm(per_branch, self.lora_A.to(x.dtype).transpose(1, 2))
        delta = torch.bmm(low, self.lora_B.to(x.dtype).transpose(1, 2))
        return out + delta.reshape_as(out) * self.scaling


def run_layer(layer: nn.Module, h: Tensor, mask: Tensor, training: bool = False) -> Tensor:
    """One BERT-style encoder layer with SDPA. `mask` is [B, L], True on real tokens."""
    attn = layer.attention.self
    B, L, D = h.shape

    def split(x: Tensor) -> Tensor:
        return x.view(B, L, attn.num_attention_heads, attn.attention_head_size).transpose(1, 2)

    out = F.scaled_dot_product_attention(
        split(attn.query(h)), split(attn.key(h)), split(attn.value(h)),
        attn_mask=mask[:, None, None, :], dropout_p=attn.dropout.p if training else 0.0,
    )
    out = layer.attention.output(out.transpose(1, 2).reshape(B, L, D), h)
    return layer.output(layer.intermediate(out), out)


class FeatherHop(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        tokenizer,
        *,
        n_heads: int = 3,
        fork_layer: int = 12,
        lora_r: int = 12,
        lora_alpha: float = 24.0,
        lora_dropout: float = 0.1,
        init_b_std: float = 1e-3,
        max_head_offset: float = 0.20,
        max_len: int = 768,
        max_len_query: int = 96,
    ):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        self.tokenizer = tokenizer
        self.n_heads = n_heads
        self.fork_layer = fork_layer
        self.max_head_offset = max_head_offset
        self.max_len = max_len
        self.max_len_query = max_len_query

        for layer in self.backbone.encoder.layer[fork_layer:]:
            for name, module in list(layer.named_modules()):
                if isinstance(module, nn.Linear) and name.endswith(LORA_TARGETS):
                    parent, _, attr = name.rpartition(".")
                    setattr(layer.get_submodule(parent), attr,
                            BranchedLoRALinear(module, n_heads, lora_r, lora_alpha, lora_dropout, init_b_std))

        D = backbone.config.hidden_size
        # How strongly to push each query away from each passage that was already read.
        self.repulsion_mlp = nn.Sequential(
            nn.Linear(2 * D, min(128, D // 2)), nn.GELU(), nn.Linear(min(128, D // 2), 1), nn.Sigmoid()
        )
        # Confidence offset of branches 1..K-1, so an unneeded branch can step back.
        gate_dim = min(128, max(32, D // 4))
        self.head_gate_mlp = nn.Sequential(nn.Linear(2 * D + 2, gate_dim), nn.GELU(), nn.Linear(gate_dim, 1))
        nn.init.zeros_(self.head_gate_mlp[-1].weight)
        nn.init.constant_(self.head_gate_mlp[-1].bias, -2.0)
        # Probability that the evidence is complete after this hop.
        halt_dim = min(256, max(32, D // 2))
        self.halt_head = nn.Sequential(
            nn.Linear(4 * D + 4, halt_dim), nn.GELU(), nn.Dropout(0.1), nn.Linear(halt_dim, 1)
        )

    # ---- loading and saving -------------------------------------------------------------------
    @classmethod
    def from_pretrained(cls, adapter_path: str | None = None, *, model_id: str = MODEL_ID,
                        device: torch.device | None = None, **kwargs) -> "FeatherHop":
        device = device or default_device()
        model = cls(*load_backbone(model_id, device), **kwargs).to(device)
        if adapter_path is not None:
            model.load_adapter(adapter_path)
        return model.eval()

    def adapter_state_dict(self) -> dict[str, Tensor]:
        """Only the trained parameters, about 20 MB for BGE-M3."""
        trained = {name for name, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k in trained}

    def load_adapter(self, path: str) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        expected = set(self.adapter_state_dict())
        if set(state) != expected:
            raise ValueError(f"Adapter does not match the model: missing {sorted(expected - set(state))[:3]}, "
                             f"unexpected {sorted(set(state) - expected)[:3]}")
        self.load_state_dict(state, strict=False)

    @property
    def device(self) -> torch.device:
        return self.repulsion_mlp[0].weight.device

    def train(self, mode: bool = True) -> "FeatherHop":
        super().train(mode)
        self.backbone.embeddings.eval()  # the stem stays deterministic
        self.backbone.encoder.layer[: self.fork_layer].eval()
        return self

    # ---- forward ------------------------------------------------------------------------------
    def _branch_vectors(self, texts: list[str], max_len: int) -> Tensor:
        """[B, K, D] unit vectors, one per branch."""
        tokens = self.tokenizer(texts, padding=True, truncation=True, max_length=max_len,
                                pad_to_multiple_of=16, return_tensors="pt")
        tokens = {k: v.to(self.device) for k, v in tokens.items()}
        mask = tokens["attention_mask"].bool()
        layers = self.backbone.encoder.layer
        with torch.no_grad():
            h = self.backbone.embeddings(input_ids=tokens["input_ids"], token_type_ids=tokens.get("token_type_ids"))
            for layer in layers[: self.fork_layer]:
                h = run_layer(layer, h, mask)

        K = self.n_heads
        h, mask = h.repeat(K, 1, 1), mask.repeat(K, 1)
        for layer in layers[self.fork_layer :]:
            if self.training:
                h = checkpoint(run_layer, layer, h, mask, True, use_reentrant=False)
            else:
                h = run_layer(layer, h, mask)
        cls = F.normalize(h[:, 0].float(), dim=-1)
        return cls.view(K, len(texts), -1).transpose(0, 1)

    def forward(self, questions: Sequence[str], histories: Sequence[Sequence[str]], q0: Tensor,
                history_vecs: Tensor | None = None) -> dict[str, Tensor]:
        """Build the queries for the next hop.

        questions     B strings
        histories     B lists of passages already read, oldest first
        q0            [B, D] frozen BGE-M3 vectors of the questions
        history_vecs  [B, T, D] index vectors of those passages, zero rows are padding

        Returns queries [B, K, D], offsets [B, K] and halt_logit [B].
        """
        B, K = len(questions), self.n_heads
        q0 = F.normalize(q0.float(), dim=-1)
        first_hop = torch.tensor([not h for h in histories], device=self.device)
        max_len = self.max_len_query if bool(first_hop.all()) else self.max_len
        q = self._branch_vectors([join_history(x, h) for x, h in zip(questions, histories)], max_len)

        has_history = history_vecs is not None and history_vecs.size(1) > 0
        if has_history:
            hist = history_vecs.float()
            valid = (hist.norm(dim=-1) > 1e-6).float()
            T = hist.size(1)
            pair = torch.cat([q.unsqueeze(2).expand(B, K, T, -1), hist.unsqueeze(1).expand(B, K, T, -1)], dim=-1)
            strength = self.repulsion_mlp(pair).squeeze(-1) * F.relu(q @ hist.transpose(1, 2)) * valid.unsqueeze(1)
            q = F.normalize(q - strength @ hist, dim=-1)

        # Hop 1: branch 0 is exactly q0, so the original single-hop query is always one of the K queries.
        q = torch.cat([torch.where(first_hop[:, None], q0, q[:, 0]).unsqueeze(1), q[:, 1:]], dim=1)

        main, aux = q[:, :1].expand(B, K - 1, -1), q[:, 1:]
        gate_in = torch.cat([aux, main, (aux * main).sum(-1, keepdim=True),
                             (aux * q0.unsqueeze(1)).sum(-1, keepdim=True)], dim=-1)
        aux_offsets = -self.max_head_offset * torch.sigmoid(self.head_gate_mlp(gate_in).squeeze(-1))
        offsets = torch.cat([aux_offsets.new_zeros(B, 1), aux_offsets], dim=1).float()

        mean = F.normalize(q.mean(dim=1), dim=-1)
        if has_history:
            sims = (hist @ q0.unsqueeze(-1)).squeeze(-1)
            count = valid.sum(1, keepdim=True)
            stats = [count / 4.0, sims.masked_fill(valid == 0, -1.0).amax(1, keepdim=True).clamp(min=0.0),
                     (sims * valid).sum(1, keepdim=True) / count.clamp(min=1.0)]
        else:
            stats = [q0.new_zeros(B, 1)] * 3
        spread = 1.0 - (q * mean.unsqueeze(1)).sum(-1).mean(1, keepdim=True)
        halt_logit = self.halt_head(torch.cat([mean, q[:, 0], q0, mean * q0, *stats, spread], dim=-1)).squeeze(-1)
        return {"queries": q, "offsets": offsets, "halt_logit": halt_logit, "first_hop": first_hop}
