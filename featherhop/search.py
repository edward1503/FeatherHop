"""Iterative retrieval: search, read the best new passage, build new queries, repeat."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch
from torch import Tensor

from featherhop.encoder import FrozenEncoder, compute_dtype, passage_text
from featherhop.model import FeatherHop

BLOCKED = -1e4


@dataclass
class Hop:
    hop: int
    beam: int
    branch: int  # which of the K queries found the passage
    row: int
    score: float


@dataclass
class Result:
    rows: list[int]  # final ranking, as rows of the index
    hops_used: int
    trace: list[Hop] = field(default_factory=list)


def branch_scores(out: dict[str, Tensor], doc_vecs: Tensor) -> Tensor:
    """[B, K, N]: similarity of every branch to every passage, plus the branch offset."""
    return out["queries"].to(doc_vecs.dtype) @ doc_vecs.T + out["offsets"].unsqueeze(-1).to(doc_vecs.dtype)


@torch.no_grad()
def multi_hop_search(model: FeatherHop, questions: Sequence[str], q0: Tensor, doc_vecs: Tensor, doc_texts: Sequence[str],
                     *, max_hops: int = 4, beams: int = 2, halt_tau: float | None = None,
                     top_k: int = 20) -> list[Result]:
    """Run one batch of questions. A passage scores max over branches of <q_m, d> + b_m.

    Beam 1 starts from the best passage. Beam 2 starts from the best passage of a *different* branch,
    which is what lets it follow the second evidence chain. With `halt_tau`, a beam stops once the halting
    head is confident; by default every question uses `max_hops` hops.
    """
    if beams not in (1, 2):
        raise ValueError("beams must be 1 or 2")
    model.eval()
    device, B, K = doc_vecs.device, len(questions), model.n_heads
    dtype = compute_dtype(device)

    def step(rows: list[int], paths: list[list[int]]):
        vecs = doc_vecs[torch.tensor(paths, device=device)] if paths[0] else None
        with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
            out = model([questions[i] for i in rows], [[doc_texts[r] for r in p] for p in paths], q0[rows], vecs)
        return branch_scores(out, doc_vecs), torch.sigmoid(out["halt_logit"].float()).tolist()

    scores, p_stop = step(list(range(B)), [[] for _ in range(B)])
    best_seen, _ = scores.max(dim=1)
    paths = [[[] for _ in range(beams)] for _ in range(B)]
    traces: list[list[Hop]] = [[] for _ in range(B)]
    hops_used = [1] * B
    stopped = [halt_tau is not None and p >= halt_tau for p in p_stop]
    active = [[not s] * beams for s in stopped]

    def commit(i: int, beam: int, hop: int, row_scores: Tensor, blocked: list[int], skip_branch: int | None = None):
        """Add the best unread passage to a beam and remember which branch found it."""
        s = row_scores.clone()
        s[:, blocked] = BLOCKED
        if skip_branch is not None and K > 1:
            s[skip_branch] = BLOCKED
        score, row = s.max(dim=0).values.max(dim=0)
        branch = int(s[:, row].argmax())
        paths[i][beam].append(int(row))
        traces[i].append(Hop(hop, beam, branch, int(row), float(score)))
        return branch

    for i in range(B):
        first_branch = commit(i, 0, 1, scores[i], [])
        if beams == 2:
            commit(i, 1, 1, scores[i], paths[i][0][:1], skip_branch=first_branch)

    for hop in range(2, max_hops + 1):
        for beam in range(beams):
            rows = [i for i in range(B) if active[i][beam]]
            if not rows:
                continue
            scores, p_stop = step(rows, [paths[i][beam] for i in rows])
            for j, i in enumerate(rows):
                best_seen[i] = torch.maximum(best_seen[i], scores[j].max(dim=0).values)
                hops_used[i] = hop
                commit(i, beam, hop, scores[j], paths[i][beam])
                if halt_tau is not None and p_stop[j] >= halt_tau:
                    active[i][beam] = False

    pool = best_seen.topk(min(top_k + max_hops * beams, len(doc_texts)), dim=-1).indices.tolist()
    single = (q0.to(doc_vecs.dtype) @ doc_vecs.T).topk(min(top_k, len(doc_texts)), dim=-1).indices.tolist()
    results = []
    for i in range(B):
        # Beam 1's path, then what only beam 2 found, then the best passages seen at any hop.
        order = single[i] if stopped[i] else [r for path in paths[i] for r in path] + pool[i]
        results.append(Result(list(dict.fromkeys(order))[:top_k], hops_used[i], traces[i]))
    return results


class MultiHopRetriever:
    """Convenience wrapper: embed a corpus once with frozen BGE-M3, then ask multi-hop questions."""

    def __init__(self, model: FeatherHop, encoder: FrozenEncoder, passages: Sequence[dict]):
        self.model, self.encoder = model, encoder
        self.passages = list(passages)
        self.texts = [passage_text(p) for p in self.passages]
        self.doc_vecs = encoder.encode_passages(self.texts)

    def search(self, questions: Sequence[str], *, batch_size: int = 48, **kwargs) -> list[Result]:
        results: list[Result] = []
        for start in range(0, len(questions), batch_size):
            batch = list(questions[start : start + batch_size])
            q0 = self.encoder.encode_queries(batch)
            results += multi_hop_search(self.model, batch, q0, self.doc_vecs, self.texts, **kwargs)
        return results
