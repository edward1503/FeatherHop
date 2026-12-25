# L0-Fork: a lightweight framework for multi-hop retrieval

Some questions need several documents, and the second one can only be found after reading the first. L0-Fork
adds that ability to an existing [BGE-M3](https://huggingface.co/BAAI/bge-m3) vector index with a 5.1M-parameter
adapter on the query side. The index is not rebuilt, and no LLM is called when indexing or searching.

| | L0-Fork | [HippoRAG 2](https://arxiv.org/abs/2502.14802) (published) |
|---|---|---|
| Average R@5 on three benchmarks | **87.5** | 87.1 |
| LLM tokens to index 11,656 passages | **0** | 12.2M |
| Time to index them | **28 s** on one RTX 5060 Ti | 99.5 min on four H100s |
| Models used to search | 0.6B encoder + 5.1M adapter | 7B encoder + 70B LLM |

A question takes about 0.2 s and 2.4 GB of GPU memory on that consumer card.

## Contributions

1. **A lightweight multi-hop framework.** One small encoder and one 20 MB adapter reach the average recall of a
   system built on a 70B LLM, with no LLM tokens, no graph and no new index.
2. **A shared-stem design.** The question and the evidence are read together from the first layer. The lower half of
   the encoder runs once and only the upper half forks into three LoRA branches, which saves a third of the layer
   passes that three separate encoders would need.
3. **An open look at what matters.** The branches can be switched off one by one, and the results are reported even
   where they [do not favour the design](#do-the-three-branches-help).

![The L0-Fork method](figures/method.png)

## How it works

1. **Read.** The question and the passages found so far go into one sequence, newest passage first.
2. **Fork.** BGE-M3 layers 0–11 run once, frozen. Layers 12–23 then run as three branches that share the frozen
   weights, each with its own LoRA (rank 12). Each branch gives one query vector.
3. **Step away from what was read.** Each query is pushed away from the vectors of the passages already read. At
   hop 1 there is nothing to read, so branch 0 is exactly the plain BGE-M3 question vector.
4. **Search.** A passage scores `max over branches of <q_m, d> + b_m`, where `b_m` is a learned offset (0 for
   branch 0, between -0.2 and 0 for the others).
5. **Repeat.** The best unread passage is added to the input. By default there are 4 hops and 2 beams, and beam 2
   starts from the best passage of a different branch.

Training uses MuSiQue only. When several gold passages can be found at the same hop, each is matched to its own
branch. From epoch 2, half of the training histories come from the model's own searches, mistakes included.

## Results

The 1,000-question sets and corpora from [HippoRAG 2](https://arxiv.org/abs/2502.14802). R@5 is the share of gold
passages in the top 5. C@5 is the share of questions with *all* gold passages in the top 5.

| | MuSiQue R@5 / C@5 | 2Wiki R@5 / C@5 | HotpotQA R@5 / C@5 |
|---|---|---|---|
| BGE-M3, one search | 53.75 / 19.80 | 71.25 / 41.60 | 85.20 / 72.00 |
| **L0-Fork** | **74.84 / 49.10** | **94.22 / 85.90** | **93.30 / 88.60** |

These come from this code and **one training seed**. The adapter was trained with the original research code. On
identical inputs (96 two-chain questions) this repository gives the same top 5 as that code, and the query vectors and
loss match too. The training script here has only been run as a short smoke test, not to the end.

The logs are in [`results/`](results).

## Accuracy against cost

R@5 on the same questions and corpora. The BGE-M3 and L0-Fork rows were measured here, the others are published
numbers. LLM tokens are for indexing the MuSiQue corpus (input plus output, output only for HyperAddress).

| | Average R@5 | MuSiQue | 2Wiki | HotpotQA | LLM tokens to index | Retrieval model |
|---|---|---|---|---|---|---|
| BGE-M3, one search | 70.1 | 53.8 | 71.3 | 85.2 | 0 | 0.6B |
| NV-Embed-v2, one search | 80.2 | 69.7 | 76.5 | 94.5 | 0 | 7B |
| [HippoRAG 2](https://arxiv.org/abs/2502.14802) | 87.1 | 74.7 | 90.4 | 96.3 | 12.2M (70B LLM) | 7B, plus a 70B LLM per question |
| **L0-Fork** | **87.5** | **74.8** | **94.2** | **93.3** | **0** | **0.6B + 5.1M adapter** |
| [PropRAG](https://arxiv.org/abs/2504.18070) | 89.9 | 78.3 | 94.1 | 97.4 | 21.1M (70B LLM) | 7B |
| [HyperAddress](https://arxiv.org/abs/2610.35412) | 93.0 | 82.9 | 97.6 | 98.4 | 2.9M (27B LLM) | 7B + 4B |

Two more retrievers use no LLM tokens. On MuSiQue they report:
[OPST](https://arxiv.org/abs/2610.40409) (73.5, a 0.6B encoder with LoRA) and
[RDR-8B](https://huggingface.co/UKPLab/RDR-8B) (80.1, an 8B model).

Measured with `scripts/benchmark.py` on an RTX 5060 Ti 16 GB, MuSiQue corpus, one question at a time:

| | |
|---|---|
| Index build, plain BGE-M3 | 28 s for 11,656 passages |
| Time per question | 213 ms with 2 beams, 127 ms with 1 beam (one BGE-M3 search: 15 ms) |
| GPU memory while searching | 2.4 GB |

**What makes it light**

- **An existing BGE-M3 index keeps working.** Passages keep one vector each and are never encoded again. The adapter
  can be replaced without touching them.
- **No text is generated**, neither when indexing nor when searching.
- **Half the network is shared.** The three branches run layers 0–11 once, so one hop costs 48 layer passes instead
  of the 72 that three separate encoders would need.

**What it does not claim.** The most accurate systems here still use an LLM to build the index. A query-side adapter
with no LLM tokens is not new by itself: OPST works that way too and is very close on MuSiQue.

## Do the three branches help?

Not clearly. `scripts/branch_usage.py` switches branches off in the trained model:

| R@5 / C@5 | 2Wiki, two-chain questions (235) | MuSiQue (400 of 1,000) |
|---|---|---|
| all three branches | 92.23 / 73.62 | 73.83 / 46.25 |
| branch 0 only after hop 1 | 92.23 / 73.62 | 73.81 / 46.00 |
| branch 0 only | **95.74 / 84.26** | 70.90 / 44.50 |

- After hop 1, branch 0 finds nearly every passage. The exception is hop 2 of beam 2 on MuSiQue, where branch 2
  finds a third of them, with almost no effect on the score.
- At hop 1, branch 2 chooses the first passage of beam 1 about 97% of the time. This helps on MuSiQue, the training
  domain, and hurts on two-chain questions such as "which of these two films has the older director".
- Branch 1 is almost unused.

So most of the gain comes from reading and searching again with a tuned query, not from having three vectors. This
only switches branches off at inference. A fair test would train a one-branch model on the same data. The table
was measured on test questions, so it should not be used to pick a setting and then report it as a result.

## Other limits

- Tested only on English, Wikipedia-style questions.
- The layer where the branches split was chosen after looking at 2Wiki test results. The weights never saw 2Wiki or
  HotpotQA, but the design did.
- Stopping early (`--halt-tau`) saves hops but loses many two-chain questions outside MuSiQue. It is off by default.
- Each question costs up to 7 adapter passes instead of one encoder pass.
- Iterative dense retrieval is not new. See [MDR](https://arxiv.org/abs/2009.12756),
  [GRITHopper](https://arxiv.org/abs/2503.07519) and [OPST](https://arxiv.org/abs/2610.40409).

## Use it

```bash
pip install -r requirements.txt
python -m pytest
```

The weights are not in this repository. With an adapter file:

```bash
python scripts/demo.py --adapter checkpoints/l0fork.pt --corpus examples/films.json \
    --question "Which film has the director who died earlier, The Blue Lantern or Harbour of Salt?"
```

```python
from l0fork import FrozenEncoder, L0Fork, MultiHopRetriever

passages = [{"title": "...", "text": "..."}]
retriever = MultiHopRetriever(L0Fork.from_pretrained("checkpoints/l0fork.pt"), FrozenEncoder.from_pretrained(), passages)
result = retriever.search(["your question"], top_k=5)[0]
print([passages[row]["title"] for row in result.rows])
```

To evaluate, put the `musique`, `2wikimultihopqa` and `hotpotqa` files from
[HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG/tree/main/reproduce/dataset) in `data/hipporag/`:

```bash
python scripts/evaluate.py --adapter checkpoints/l0fork.pt
```

To train, download [MuSiQue-Ans v1.0](https://github.com/StonyBrookNLP/musique). The original run took about 5.5
hours and 5.5 GB of GPU memory. `--smoke` checks the setup first.

```bash
python scripts/train.py --musique data/musique/musique_ans_v1.0_train.jsonl --out checkpoints/l0fork.pt
```

## Code

| File | What it does |
|---|---|
| `l0fork/model.py` | the frozen layers, the branches and the query vectors |
| `l0fork/search.py` | the hop-by-hop search with two beams |
| `l0fork/loss.py` | matching gold passages to branches, and the training loss |
| `l0fork/states.py` | training examples |
| `l0fork/data.py` | loading MuSiQue and the HippoRAG 2 sets |
| `scripts/benchmark.py` | index time, time per question and memory |
| `figures/make_method_figure.py` | draws the figure above |
