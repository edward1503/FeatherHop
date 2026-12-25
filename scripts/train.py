"""Train the adapter on MuSiQue. The backbone and the index stay frozen.

    python scripts/train.py --musique data/musique/musique_ans_v1.0_train.jsonl --out checkpoints/featherhop.pt
"""
import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from featherhop import FrozenEncoder, FeatherHop  # noqa: E402
from featherhop.data import Embedded, embed, load_musique, split_by_component, with_own_passages  # noqa: E402
from featherhop.encoder import compute_dtype  # noqa: E402
from featherhop.loss import set_covering_loss  # noqa: E402
from featherhop.metrics import recall_and_coverage  # noqa: E402
from featherhop.search import branch_scores, multi_hop_search  # noqa: E402
from featherhop.states import State, gold_prefix_states, joined_question_states, rollout_states, single_hop_states  # noqa: E402

N_NEGATIVES, NEGATIVE_POOL, N_CANDIDATES = 15, 100, 26  # 26 = 3 targets + 4 gold + 4 read passages + 15 negatives


def make_batches(states: list[State], size: int, rng: np.random.Generator) -> list[list[State]]:
    """Batch states with equally long histories, so short inputs are not padded to 768 tokens."""
    buckets: dict[int, list[State]] = {}
    for s in states:
        buckets.setdefault(len(s.history), []).append(s)
    batches = []
    for bucket in buckets.values():
        order = rng.permutation(len(bucket))
        batches += [[bucket[i] for i in order[k : k + size]] for k in range(0, len(bucket), size)]
    rng.shuffle(batches)
    return batches


def candidates(state: State, mined: list[int]) -> tuple[list[int], int, int]:
    """Row ids ordered as targets, other gold (ignored), wrongly read passages and hard negatives (both negative)."""
    other = [g for g in dict.fromkeys(state.gold) if g not in state.targets][:4]
    wrong = [h for h in state.history if h not in state.gold][:4]
    row = state.targets + other + wrong
    row += [m for m in mined if m not in row and m not in state.gold][: N_CANDIDATES - len(row)]
    return row, len(state.targets), len(other)


def train_step(model: FeatherHop, batch: list[State], data: Embedded) -> dict[str, torch.Tensor]:
    device = data.doc_vecs.device
    history = torch.tensor([s.history for s in batch], dtype=torch.long, device=device)
    with torch.autocast(device.type, dtype=compute_dtype(device), enabled=device.type == "cuda"):
        out = model([s.question for s in batch], [[data.texts[r] for r in s.history] for s in batch],
                    torch.stack([s.q0 for s in batch]).to(device),
                    data.doc_vecs[history] if history.size(1) else None)
    with torch.no_grad():
        mined = branch_scores(out, data.doc_vecs).amax(1).topk(NEGATIVE_POOL).indices.tolist()

    rows = []
    is_target, is_ignored = torch.zeros(2, len(batch), N_CANDIDATES, dtype=torch.bool)
    oracle = torch.zeros(len(batch), N_CANDIDATES, data.doc_vecs.size(1))
    for i, (s, m) in enumerate(zip(batch, mined)):
        row, n_targets, n_other = candidates(s, m)
        rows.append(row)
        is_target[i, :n_targets] = True
        is_ignored[i, n_targets : n_targets + n_other] = True
        oracle[i, :n_targets] = torch.stack(s.oracle)
    return set_covering_loss(
        out, data.doc_vecs[torch.tensor(rows, device=device)], is_target.to(device), is_ignored.to(device),
        oracle.to(device), torch.tensor([float(s.last_hop) for s in batch], device=device),
        torch.tensor([s.single_hop for s in batch], device=device),
    )


def validate(model: FeatherHop, data: Embedded, batch_size: int = 48) -> tuple[float, float]:
    rankings = []
    for k in range(0, len(data.questions), batch_size):
        texts = [q.text for q in data.questions[k : k + batch_size]]
        q0 = data.q0[k : k + batch_size].to(data.doc_vecs.device)
        rankings += [r.rows for r in multi_hop_search(model, texts, q0, data.doc_vecs, data.texts, beams=1)]
    return recall_and_coverage(rankings, [q.gold for q in data.questions], 5)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--musique", required=True)
    ap.add_argument("--out", type=Path, default=Path("checkpoints/featherhop.pt"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache"), help="where BGE-M3 vectors are stored")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="a few steps on a small subset, to check the setup")
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data = load_musique(args.musique)
    if args.smoke:
        data = with_own_passages(data.questions[:: len(data.questions) // 600], data.passages)
        args.epochs = 2
    train_set, val_set = split_by_component(data, n_held=20 if args.smoke else 300, seed=args.seed)
    tag = "smoke" if args.smoke else "full"
    encoder = FrozenEncoder.from_pretrained()
    train = embed(train_set, encoder, args.cache / f"{tag}_train_s{args.seed}.pt")
    val = embed(val_set, encoder, args.cache / f"{tag}_val_s{args.seed}.pt")
    print(f"train {len(train.questions)} questions, val {len(val.questions)}, {len(train.texts)} passages", flush=True)

    model = FeatherHop.from_pretrained()
    heads = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    lora = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    optimizer = torch.optim.AdamW([{"params": lora, "lr": args.lr}, {"params": heads, "lr": 2.5 * args.lr}],
                                  weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=compute_dtype(train.doc_vecs.device) == torch.float16)

    rng = np.random.default_rng(args.seed)
    single = single_hop_states(train, encoder, rng)
    n_epoch = len(gold_prefix_states(train)) + len(joined_question_states(train, rng)) + len(single)
    total = 3 * args.epochs if args.smoke else math.ceil(n_epoch / args.batch_size) * args.epochs
    warmup = max(1, int(0.05 * total))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup) * (
        0.08 + 0.46 * (1 + math.cos(math.pi * min(1.0, s / total)))))

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        rng = np.random.default_rng(args.seed + 101 * epoch)
        states = gold_prefix_states(train)
        if epoch > 1:  # half gold histories, half histories the model produces itself
            reached = rollout_states(model, train)
            n_reached = min(len(reached), len(states) // 2)
            keep = rng.choice(len(states), size=len(states) - n_reached, replace=False)
            states = [states[i] for i in keep] + [reached[i] for i in rng.choice(len(reached), n_reached, replace=False)]
        batches = make_batches(states + joined_question_states(train, rng) + single, args.batch_size, rng)
        model.train()
        seen = 0.0
        for i, batch in enumerate(batches[:3] if args.smoke else batches, 1):
            losses = train_step(model, batch, train)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(losses["total"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(lora + heads, 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            seen += float(losses["total"].detach())
            if i % 250 == 0 or args.smoke:
                print(f"  epoch {epoch} step {i}/{len(batches)} loss {seen / i:.3f}", flush=True)
        recall, coverage = validate(model, val)
        print(f"epoch {epoch}: val R@5 {recall:.2f}  C@5 {coverage:.2f}  ({(time.time() - start) / 60:.1f} min)", flush=True)
        if recall + coverage > best:
            best = recall + coverage
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.adapter_state_dict(), args.out)


if __name__ == "__main__":
    main()
