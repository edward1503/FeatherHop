"""Dataset loading: MuSiQue for training, the HippoRAG 2 question sets for evaluation."""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import Tensor

from featherhop.encoder import FrozenEncoder, passage_text

REFERENCE = re.compile(r"#(\d+)")


@dataclass
class Question:
    qid: str
    text: str
    gold: list[int]  # rows of the gold passages, in reasoning order
    kind: str = ""
    depends_on: list[list[int]] | None = None  # hop positions that must be solved first
    subquestions: list[str] | None = None
    pool: list[int] | None = None  # every passage that came with the question, distractors included


@dataclass
class Dataset:
    questions: list[Question]
    passages: list[dict]  # {"title", "text"}


@dataclass
class Embedded:
    """A dataset together with its frozen BGE-M3 vectors."""

    questions: list[Question]
    texts: list[str]
    doc_vecs: Tensor
    q0: Tensor  # CPU
    oracle: list[Tensor]  # per question [n_hops, D] on CPU, empty when there are no sub-questions


def embed(data: Dataset, encoder: FrozenEncoder, cache: Path | None = None) -> Embedded:
    texts = [passage_text(p) for p in data.passages]
    if cache is not None and cache.exists():
        saved = torch.load(cache, weights_only=True)
        if len(saved["docs"]) != len(texts) or len(saved["q0"]) != len(data.questions):
            raise ValueError(f"{cache} was built from different data; delete it and run again")
    else:
        subs = [s for q in data.questions for s in q.subquestions or []]
        saved = {
            "docs": encoder.encode_passages(texts).cpu(),
            "q0": encoder.encode_queries([q.text for q in data.questions]).cpu(),
            "subs": encoder.encode_queries(subs).cpu(),
        }
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(saved, cache)
    oracle = list(torch.split(saved["subs"], [len(q.subquestions or []) for q in data.questions]))
    return Embedded(data.questions, texts, saved["docs"].to(encoder.device), saved["q0"], oracle)


# ---- evaluation: files from https://github.com/OSU-NLP-Group/HippoRAG (reproduce/dataset) -----------
def load_hipporag(folder: str | Path, name: str) -> Dataset:
    """name is one of musique, 2wikimultihopqa, hotpotqa."""
    folder = Path(folder)
    corpus = json.loads((folder / f"{name}_corpus.json").read_text(encoding="utf-8"))
    raw = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    row = {(p["title"], p["text"]): i for i, p in enumerate(corpus)}
    joiner = "" if name == "hotpotqa" else " "

    questions = []
    for r in raw:
        if name == "musique":
            keys = [(p["title"], p["paragraph_text"]) for p in r["paragraphs"] if p["is_supporting"]]
            kind = f"{len(r['question_decomposition'])}hop"
        else:
            context = {title: joiner.join(sentences) for title, sentences in r["context"]}
            titles = dict.fromkeys(fact[0] for fact in r["supporting_facts"])
            keys = [(t, context[t]) for t in titles]
            kind = r["type"]
        questions.append(Question(r.get("id") or r["_id"], r["question"], [row[k] for k in keys], kind))
    return Dataset(questions, corpus)


# ---- training: MuSiQue-Ans v1.0 -------------------------------------------------------------------
def _resolve(subquestion: str, answers: list[str]) -> str:
    """Replace `#k` with the answer of hop k and turn `subject >> relation` into `relation of subject`."""
    text = REFERENCE.sub(lambda m: answers[int(m[1]) - 1] if 1 <= int(m[1]) <= len(answers) else m[0], subquestion)
    if ">>" in text:
        subject, relation = (s.strip() for s in text.split(">>", 1))
        text = f"{relation} of {subject}"
    return " ".join(text.split())


def load_musique(path: str | Path) -> Dataset:
    row: dict[tuple[str, str], int] = {}
    questions = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r.get("answerable", True):
                continue
            by_idx = {p["idx"]: row.setdefault((p["title"], p["paragraph_text"]), len(row)) for p in r["paragraphs"]}
            gold, deps, subs, answers = [], [], [], []
            for i, hop in enumerate(r["question_decomposition"]):
                gold.append(by_idx[hop["paragraph_support_idx"]])
                deps.append(sorted({int(k) - 1 for k in REFERENCE.findall(hop["question"]) if 1 <= int(k) <= i}))
                subs.append(_resolve(hop["question"], answers))
                answers.append(hop["answer"])
            if len(set(gold)) == len(gold):
                questions.append(Question(r["id"], r["question"], gold, r["id"].split("__")[0], deps, subs,
                                          sorted(set(by_idx.values()))))
    return Dataset(questions, [{"title": title, "text": text} for title, text in row])


def with_own_passages(questions: list[Question], passages: list[dict]) -> Dataset:
    """Keep only the passages that came with these questions."""
    rows = sorted({row for q in questions for row in q.pool})
    new = {row: i for i, row in enumerate(rows)}
    moved = [replace(q, gold=[new[g] for g in q.gold], pool=[new[p] for p in q.pool]) for q in questions]
    return Dataset(moved, [passages[row] for row in rows])


def split_by_component(data: Dataset, n_held: int = 300, seed: int = 42) -> tuple[Dataset, Dataset]:
    """Hold out validation questions that share no single-hop question with training.

    MuSiQue builds its questions from shared single-hop questions, so a random split leaks. All single-hop
    questions inside `n_held` sampled questions are held out, and questions that mix both sides are dropped.
    """
    def parts(q: Question) -> set[str]:
        return set(re.findall(r"\d+", q.qid.split("__", 1)[1]))

    questions = sorted(data.questions, key=lambda q: q.qid)
    held = set().union(*(parts(q) for q in random.Random(seed).sample(questions, 500)[:n_held]))
    val = [q for q in questions if parts(q) <= held]
    train = [q for q in questions if not parts(q) & held]
    return Dataset(train, data.passages), with_own_passages(val, data.passages)
