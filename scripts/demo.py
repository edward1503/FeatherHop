"""Ask one multi-hop question over a small JSON corpus and print what each hop found.

    python scripts/demo.py --adapter checkpoints/featherhop.pt --corpus examples/films.json \\
        --question "Which film has the director who died earlier, The Blue Lantern or Harbour of Salt?"
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from featherhop import FrozenEncoder, FeatherHop, MultiHopRetriever  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--corpus", required=True, help='JSON list of {"title": ..., "text": ...}')
    ap.add_argument("--question", required=True)
    ap.add_argument("--hops", type=int, default=4)
    ap.add_argument("--beams", type=int, default=2)
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    passages = json.loads(Path(args.corpus).read_text(encoding="utf-8"))
    encoder = FrozenEncoder.from_pretrained()
    retriever = MultiHopRetriever(FeatherHop.from_pretrained(args.adapter), encoder, passages)

    plain = (encoder.encode_queries([args.question]) @ retriever.doc_vecs.T)[0].topk(min(args.top_k, len(passages)))
    print("BGE-M3, one search:")
    for i, row in enumerate(plain.indices.tolist(), 1):
        print(f"  {i}. {passages[row]['title']}")

    result = retriever.search([args.question], max_hops=args.hops, beams=args.beams, top_k=args.top_k)[0]
    print("\nFeatherHop, hop by hop:")
    for hop in sorted(result.trace, key=lambda h: (h.beam, h.hop)):
        print(f"  beam {hop.beam + 1}, hop {hop.hop}, branch {hop.branch}: {passages[hop.row]['title']} ({hop.score:.3f})")
    print("\nFinal ranking:")
    for i, row in enumerate(result.rows, 1):
        print(f"  {i}. {passages[row]['title']}")


if __name__ == "__main__":
    main()
