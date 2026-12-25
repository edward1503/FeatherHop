# FeatherHop: a lightweight framework for multi-hop retrieval

Some questions need several documents, and the second one can only be found after reading the first. FeatherHop
adds that ability to an existing [BGE-M3](https://huggingface.co/BAAI/bge-m3) vector index with a small query-side
adapter: 5.1M weights, about 20 MB. The index is not rebuilt, and no LLM is called when indexing or searching.

![The FeatherHop framework](figures/method.png)

## Framework

1. **Read.** The question and the passages found so far go into one sequence, newest passage first.
2. **Fork.** BGE-M3 layers 0–11 run once, frozen. Layers 12–23 run as three branches that share the frozen weights,
   each with its own LoRA. Each branch gives one query vector.
3. **Step away.** Each query is pushed away from the passages already read. At hop 1, branch 0 is the plain BGE-M3
   question vector.
4. **Search.** A passage scores `max over branches of <q_m, d> + b_m`, where `b_m` is a small learned offset.
5. **Repeat.** The best new passage is added to the input. The default is 4 hops with 2 beams.

**Why it is light**

- **The index stays as it is.** One vector per passage, never encoded again.
- **No text is generated**, and there is no graph to build.
- **Half the network is shared.** One hop costs 48 layer passes instead of the 72 that three encoders would need.
- **It runs on a consumer GPU.** About 0.2 s per question and 2.4 GB of memory on an RTX 5060 Ti.

The adapter is trained on MuSiQue only. 2Wiki and HotpotQA are never used for training.

## Results

All tables use the 1,000-question sets and corpora from HippoRAG 2.

**Against plain BGE-M3.** R@5 is the share of gold passages in the top 5. C@5 is the share of questions with *all* gold
passages in the top 5.

| R@5 / C@5 | MuSiQue | 2Wiki | HotpotQA |
|---|---|---|---|
| BGE-M3, one search | 53.75 / 19.80 | 71.25 / 41.60 | 85.20 / 72.00 |
| **FeatherHop** | **74.84 / 49.10** | **94.22 / 85.90** | **93.30 / 88.60** |

**Against other systems (R@5).** The BGE-M3 and FeatherHop rows were measured here, the others are published numbers.
LLM tokens are for indexing the 11,656 MuSiQue passages.

| | Average | MuSiQue | 2Wiki | HotpotQA | LLM tokens to index | Models used to search |
|---|---|---|---|---|---|---|
| BGE-M3, one search | 70.1 | 53.8 | 71.3 | 85.2 | 0 | 0.6B |
| NV-Embed-v2, one search | 80.2 | 69.7 | 76.5 | 94.5 | 0 | 7B |
| [HippoRAG 2](https://arxiv.org/abs/2502.14802) | 87.1 | 74.7 | 90.4 | 96.3 | 12.2M | 7B + 70B LLM |
| **FeatherHop** | **87.5** | **74.8** | **94.2** | **93.3** | **0** | **0.6B + 5.1M adapter** |
| [PropRAG](https://arxiv.org/abs/2504.18070) | 89.9 | 78.3 | 94.1 | 97.4 | 21.1M | 7B |
| [HyperAddress](https://arxiv.org/abs/2610.35412) | 93.0 | 82.9 | 97.6 | 98.4 | 2.9M (output only) | 7B + 4B |
| [OPST](https://arxiv.org/abs/2610.40409) | | 73.5 | | | 0 | 0.6B + LoRA |
| [RDR-8B](https://huggingface.co/UKPLab/RDR-8B) | | 80.1 | | | 0 | 8B |

**Cost, next to HippoRAG 2.** The hardware differs, so read the times as orders of magnitude.

| | FeatherHop | HippoRAG 2 (published) |
|---|---|---|
| Time to index 11,656 passages | **28 s**, one RTX 5060 Ti | 99.5 min, four H100s |
| LLM tokens to index them | **0** | 12.2M |

FeatherHop's numbers come from one training seed. An ablation of the three branches, the known limits and the logs are
in [`results/`](results).

## Run it

The trained adapter is not in this repository yet.

```bash
pip install -r requirements.txt
python -m pytest
python scripts/train.py --musique data/musique/musique_ans_v1.0_train.jsonl --out checkpoints/featherhop.pt
python scripts/evaluate.py --adapter checkpoints/featherhop.pt --data data/hipporag
python scripts/demo.py --adapter checkpoints/featherhop.pt --corpus examples/films.json \
    --question "Which film has the director who died earlier, The Blue Lantern or Harbour of Salt?"
```

Data: [MuSiQue-Ans v1.0](https://github.com/StonyBrookNLP/musique) for training, and the
[HippoRAG question sets](https://github.com/OSU-NLP-Group/HippoRAG/tree/main/reproduce/dataset) for evaluation.
