"""Which branch finds the passages, and what happens when branches 1 and 2 are switched off?

Inference-only ablation on a trained adapter. Switching a branch off is not the same as training without it.

    python scripts/branch_usage.py --adapter checkpoints/featherhop.pt --dataset 2wikimultihopqa --kind bridge_comparison
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import featherhop.search as search  # noqa: E402
from featherhop import FrozenEncoder, FeatherHop, MultiHopRetriever  # noqa: E402
from featherhop.data import load_hipporag  # noqa: E402
from featherhop.metrics import recall_and_coverage  # noqa: E402

all_branches = search.branch_scores


def main_only_after_hop1(out, doc_vecs):
    scores = all_branches(out, doc_vecs)
    scores[~out["first_hop"], 1:] = search.BLOCKED
    return scores


def main_only(out, doc_vecs):
    """Copies of branch 0, so beam 2 starts from the second-best passage of plain BGE-M3."""
    return all_branches(out, doc_vecs)[:, :1].repeat(1, out["queries"].size(1), 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--data", default="data/hipporag")
    ap.add_argument("--dataset", default="2wikimultihopqa")
    ap.add_argument("--kind", help="keep only one question type")
    ap.add_argument("--limit", type=int, help="use an evenly spaced subset of this size")
    args = ap.parse_args()

    data = load_hipporag(args.data, args.dataset)
    questions = [q for q in data.questions if args.kind in (None, q.kind)]
    if args.limit:
        questions = questions[:: max(1, len(questions) // args.limit)][: args.limit]
    retriever = MultiHopRetriever(FeatherHop.from_pretrained(args.adapter), FrozenEncoder.from_pretrained(), data.passages)
    golds = [q.gold for q in questions]
    print(f"{args.dataset} {args.kind or 'all types'}: {len(questions)} questions")
    for name, rule in (("all branches", all_branches), ("branch 0 only after hop 1", main_only_after_hop1),
                       ("branch 0 only", main_only)):
        search.branch_scores = rule
        found = retriever.search([q.text for q in questions])
        recall, coverage = recall_and_coverage([r.rows for r in found], golds, 5)
        print(f"  {name:<26} R@5 {recall:.2f}  C@5 {coverage:.2f}", flush=True)
        if rule is all_branches:
            for beam in (0, 1):
                for hop in range(1, 5):
                    n = Counter(h.branch for r in found for h in r.trace if (h.beam, h.hop) == (beam, hop))
                    print(f"    beam {beam + 1} hop {hop}: " + "  ".join(f"branch {b} {100 * n[b] / len(found):.1f}%" for b in range(3)))


if __name__ == "__main__":
    main()
