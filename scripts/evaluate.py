"""Evaluate an adapter on the HippoRAG 2 question sets, next to plain BGE-M3.

    python scripts/evaluate.py --adapter checkpoints/featherhop.pt --data data/hipporag --datasets 2wikimultihopqa
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from featherhop import FrozenEncoder, FeatherHop, MultiHopRetriever  # noqa: E402
from featherhop.data import load_hipporag  # noqa: E402
from featherhop.metrics import recall_and_coverage  # noqa: E402


def report(name: str, rankings, questions) -> dict:
    golds = [q.gold for q in questions]
    row = {}
    for k in (5, 10):
        row[f"R@{k}"], row[f"C@{k}"] = recall_and_coverage(rankings, golds, k)
    two_chain = [i for i, q in enumerate(questions) if q.kind == "bridge_comparison"]
    if two_chain:
        row["two-chain C@5"] = recall_and_coverage([rankings[i] for i in two_chain], [golds[i] for i in two_chain], 5)[1]
    print(f"  {name:<20}" + "  ".join(f"{k} {v:.2f}" for k, v in row.items()), flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--data", default="data/hipporag")
    ap.add_argument("--datasets", nargs="+", default=["musique", "2wikimultihopqa", "hotpotqa"])
    ap.add_argument("--hops", type=int, default=4)
    ap.add_argument("--beams", type=int, default=2)
    ap.add_argument("--halt-tau", type=float, default=None, help="stop early above this confidence (default: off)")
    ap.add_argument("--out", type=Path, help="optional JSON file for the results")
    args = ap.parse_args()

    encoder, model = FrozenEncoder.from_pretrained(), FeatherHop.from_pretrained(args.adapter)
    results = {}
    for name in args.datasets:
        data = load_hipporag(args.data, name)
        print(f"{name}: {len(data.questions)} questions, {len(data.passages)} passages", flush=True)
        retriever = MultiHopRetriever(model, encoder, data.passages)
        texts = [q.text for q in data.questions]
        plain = (encoder.encode_queries(texts) @ retriever.doc_vecs.T).topk(20).indices.tolist()
        start = time.time()
        found = retriever.search(texts, max_hops=args.hops, beams=args.beams, halt_tau=args.halt_tau)
        seconds = time.time() - start
        results[name] = {"bge-m3": report("BGE-M3, one search", plain, data.questions),
                         "featherhop": report("FeatherHop", [r.rows for r in found], data.questions),
                         "hops": sum(r.hops_used for r in found) / len(found)}
        print(f"  {seconds:.0f}s for {len(texts)} questions, {results[name]['hops']:.2f} hops on average", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
