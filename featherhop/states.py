"""Training examples. Each one is a retrieval state: what was asked, what was read, what is needed next."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from featherhop.data import Embedded, Question
from featherhop.encoder import FrozenEncoder
from featherhop.model import FeatherHop
from featherhop.search import multi_hop_search

JOINERS = ("{} Also, {}", "Both questions: {} And {}", "{} In addition, {}")


@dataclass
class State:
    question: str
    q0: Tensor
    history: list[int]
    targets: list[int]  # gold passages that can be found now
    oracle: list[Tensor]  # sub-question vector of each target
    gold: list[int]  # all gold passages of the question
    last_hop: bool
    single_hop: bool = False


def next_state(q: Question, q0: Tensor, oracle: Tensor, history: list[int]) -> State | None:
    """Targets are the missing gold passages whose prerequisites have already been read."""
    read = set(history)
    missing = [i for i, g in enumerate(q.gold) if g not in read]
    if not missing:
        return None
    ready = [i for i in missing if all(q.gold[d] in read for d in q.depends_on[i])]
    targets = (ready or missing[:1])[:3]
    return State(q.text, q0, list(history), [q.gold[i] for i in targets], [oracle[i] for i in targets], q.gold,
                 last_hop=len(missing) == 1 and bool(ready))


def gold_prefix_states(data: Embedded, hard_repeat: int = 2) -> list[State]:
    """Every prefix of the gold chain. Questions with 3+ hops or a joining hop are repeated."""
    states = []
    for q, q0, oracle in zip(data.questions, data.q0, data.oracle):
        roots = [i for i, d in enumerate(q.depends_on) if not d]
        hard = len(q.gold) >= 3 or any(len(d) >= 2 for d in q.depends_on)
        histories = [q.gold[:k] for k in range(len(q.gold))]
        if len(roots) >= 2:
            histories.append([q.gold[roots[1]]])  # the other root was found first
        states += [next_state(q, q0, oracle, h) for h in histories] * (hard_repeat if hard else 1)
    return states


def rollout_states(model: FeatherHop, data: Embedded, max_hops: int = 4, batch_size: int = 48) -> list[State]:
    """States the current model really reaches, wrong passages included."""
    states = []
    for start in range(0, len(data.questions), batch_size):
        idx = range(start, min(start + batch_size, len(data.questions)))
        found = multi_hop_search(model, [data.questions[i].text for i in idx],
                                 data.q0[start : start + batch_size].to(data.doc_vecs.device), data.doc_vecs, data.texts,
                                 max_hops=max_hops - 1, beams=1)
        for i, result in zip(idx, found):
            path = [hop.row for hop in result.trace]
            for t in range(1, len(path) + 1):
                state = next_state(data.questions[i], data.q0[i], data.oracle[i], path[:t])
                if state is not None:
                    states.append(state)
    return states


def joined_question_states(data: Embedded, rng: np.random.Generator, ratio: float = 0.22) -> list[State]:
    """Glue two 2-hop questions together, so that two independent chains have to be followed at once."""
    two_hop = [i for i, q in enumerate(data.questions) if len(q.gold) == 2]
    states = []
    for n in range(int(len(data.questions) * ratio * 0.5)):
        a, b = (int(i) for i in rng.choice(two_hop, size=2, replace=False))
        ga, gb = data.questions[a].gold, data.questions[b].gold
        if set(ga) & set(gb):
            continue
        text = JOINERS[n % len(JOINERS)].format(data.questions[a].text, data.questions[b].text)
        q0 = torch.nn.functional.normalize(data.q0[a] + data.q0[b], dim=-1)
        oa, ob = data.oracle[a], data.oracle[b]
        for history, targets, oracle in (
            ([], [ga[0], gb[0]], [oa[0], ob[0]]),
            ([ga[0]], [ga[1], gb[0]], [oa[1], ob[0]]),
            ([ga[0], gb[0]], [ga[1], gb[1]], [oa[1], ob[1]]),
        ):
            states.append(State(text, q0, history, targets, oracle, ga + gb, last_hop=False))
    return states


def single_hop_states(data: Embedded, encoder: FrozenEncoder, rng: np.random.Generator, ratio: float = 0.12) -> list[State]:
    """First sub-questions on their own: the model must learn when one hop is enough."""
    pool = [(q.subquestions[0], q.gold[0]) for q in data.questions
            if "?" in q.subquestions[0] and len(q.subquestions[0].split()) >= 4]
    picked = [pool[i] for i in rng.choice(len(pool), size=min(len(pool), int(len(data.questions) * ratio)), replace=False)]
    vecs = encoder.encode_queries([text for text, _ in picked]).cpu()
    return [State(text, v, [], [g], [v], [g], last_hop=True, single_hop=True) for (text, g), v in zip(picked, vecs)]
