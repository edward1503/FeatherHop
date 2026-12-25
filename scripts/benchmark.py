"""Time the index build and single questions (batch size 1), with the peak GPU memory.

    python scripts/benchmark.py --adapter checkpoints/featherhop.pt --dataset 2wikimultihopqa
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from featherhop import FrozenEncoder, FeatherHop, MultiHopRetriever  # noqa: E402
from featherhop.data import load_hipporag  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--data", default="data/hipporag")
    ap.add_argument("--dataset", default="2wikimultihopqa")
    ap.add_argument("--questions", type=int, default=50)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        ap.error("this benchmark needs a CUDA GPU")

    data = load_hipporag(args.data, args.dataset)
    encoder, model = FrozenEncoder.from_pretrained(), FeatherHop.from_pretrained(args.adapter)
    trained = model.adapter_state_dict()
    print(f"{torch.cuda.get_device_name()}, {len(data.passages)} passages")
    print(f"trained weights: {sum(v.numel() for v in trained.values()) / 1e6:.2f}M")

    encoder.encode_passages(["warm up"] * 64)
    torch.cuda.synchronize()
    start = time.perf_counter()
    retriever = MultiHopRetriever(model, encoder, data.passages)
    torch.cuda.synchronize()
    print(f"index build: {time.perf_counter() - start:.0f} s")

    step = len(data.questions) // args.questions
    texts = [q.text for q in data.questions[::step]][: args.questions]

    def plain(question: str) -> None:
        (encoder.encode_queries([question]) @ retriever.doc_vecs.T).topk(5).indices.tolist()

    runs = {"BGE-M3, one search": plain,
            "FeatherHop, 1 beam": lambda q: retriever.search([q], beams=1),
            "FeatherHop, 2 beams": lambda q: retriever.search([q], beams=2)}
    torch.cuda.reset_peak_memory_stats()
    for name, run in runs.items():
        times = []
        for question in texts[:5] + texts:  # the first five are warm-up
            torch.cuda.synchronize()
            start = time.perf_counter()
            run(question)
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - start))
        print(f"{name:<20} median {statistics.median(times[5:]):.0f} ms per question", flush=True)
    print(f"peak GPU memory while searching: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB (two copies of BGE-M3)")


if __name__ == "__main__":
    main()
