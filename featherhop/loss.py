"""Set-covering loss: every passage we need now is assigned to its own branch."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass
class LossWeights:
    temperature: float = 0.05
    beta: float = 12.0  # sharpness of the soft max over branches in the denominator
    align: float = 2.0
    halt: float = 0.60
    diversity: float = 0.20
    max_cos: float = 0.82  # branches closer than this are pushed apart
    single_hop_gate: float = 0.15


def assign_branches(scores: Tensor, targets: list[int], branches: list[int]) -> list[tuple[int, int]]:
    """Best one-to-one matching of target columns to branches. `scores` is [K, C]. Extra targets go greedy."""
    core, extra = targets[: len(branches)], targets[len(branches) :]
    best = max(permutations(branches, len(core)),
               key=lambda p: sum(float(scores[m, c]) for m, c in zip(p, core)))
    return list(zip(best, core)) + [(int(scores[:, c].argmax()), c) for c in extra]


def set_covering_loss(
    out: dict[str, Tensor],
    cand_vecs: Tensor,  # [B, C, D]
    is_target: Tensor,  # [B, C] passages needed at this hop
    is_ignored: Tensor,  # [B, C] other gold passages of the question, never used as negatives
    oracle_vecs: Tensor,  # [B, C, D] embedding of the gold sub-question of each target, zeros if unknown
    halt_label: Tensor,  # [B] 1 when this hop finds the last missing passage
    single_hop: Tensor,  # [B] bool
    w: LossWeights = LossWeights(),
) -> dict[str, Tensor]:
    q, offsets = out["queries"].float(), out["offsets"].float()
    B, K, _ = q.shape
    scores = q @ cand_vecs.float().transpose(1, 2) + offsets.unsqueeze(-1)  # [B, K, C]

    # Negatives are scored with a soft max over *all* branches, so no branch may sit next to a distractor.
    negatives = torch.logsumexp(w.beta * scores, dim=1) / w.beta
    log_neg = torch.logsumexp((negatives / w.temperature).masked_fill(is_target | is_ignored, -1e9), dim=-1)

    retrieval, align = [], []
    scores_cpu, targets_cpu = scores.detach().cpu(), is_target.cpu()
    for b in range(B):
        targets = targets_cpu[b].nonzero().flatten().tolist()
        if not targets:
            continue
        # At hop 1 branch 0 is the frozen q0 and cannot learn, so real multi-hop targets use the others.
        frozen_main = bool(out["first_hop"][b]) and not bool(single_hop[b]) and K > 1
        pairs = assign_branches(scores_cpu[b], targets, list(range(1 if frozen_main else 0, K)))
        row = []
        for m, c in pairs:
            positive = scores[b, m, c] / w.temperature
            row.append(torch.logaddexp(positive, log_neg[b]) - positive)
            if float(oracle_vecs[b, c].abs().sum()) > 0:
                align.append(1.0 - (q[b, m] * oracle_vecs[b, c]).sum())
        retrieval.append(torch.stack(row).mean())

    zero = q.sum() * 0.0
    loss_ret = torch.stack(retrieval).mean() if retrieval else zero
    loss_align = torch.stack(align).mean() if align else zero

    loss_div = zero
    if K > 1:
        pairs = torch.triu_indices(K, K, offset=1, device=q.device)
        excess = F.relu((q @ q.transpose(1, 2))[:, pairs[0], pairs[1]] - w.max_cos).pow(2)
        multi = (~single_hop).float().unsqueeze(-1)
        loss_div = (excess * multi).sum() / (multi.sum() * excess.size(1)).clamp(min=1.0)

    loss_halt = F.binary_cross_entropy_with_logits(out["halt_logit"].float(), halt_label.float(),
                                                   pos_weight=q.new_tensor(2.0))
    # On single-hop questions the extra branches should step back (offset below -0.15).
    loss_gate = F.relu(offsets[single_hop, 1:] + 0.15).mean() if K > 1 and bool(single_hop.any()) else zero

    total = (loss_ret + w.align * loss_align + w.diversity * loss_div + w.halt * loss_halt
             + w.single_hop_gate * loss_gate)
    return {"total": total, "retrieval": loss_ret, "align": loss_align, "diversity": loss_div,
            "halt": loss_halt, "gate": loss_gate}
