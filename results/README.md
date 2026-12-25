# Result notes

| File | Made by |
|---|---|
| `evaluate_seed42.txt` | `scripts/evaluate.py` |
| `branch_usage_seed42.txt` | `scripts/branch_usage.py` |
| `benchmark_rtx5060ti.txt` | `scripts/benchmark.py` |

These come from this code and **one training seed**. The adapter was trained with the original research code. On
identical inputs (96 two-chain questions) this repository gives the same top 5 as that code, and the query vectors and
loss match too. The training script here has only been run as a short smoke test, not to the end.

## Do the three branches help?

Not clearly. `../scripts/branch_usage.py` switches branches off in the trained model:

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

## Limits

- Tested only on English, Wikipedia-style questions.
- The layer where the branches split was chosen after looking at 2Wiki test results. The weights never saw 2Wiki or
  HotpotQA, but the design did.
- Stopping early (`--halt-tau`) saves hops but loses many two-chain questions outside MuSiQue. It is off by default.
- Each question costs up to 7 adapter passes instead of one encoder pass.
- Iterative dense retrieval is not new. See [MDR](https://arxiv.org/abs/2009.12756),
  [GRITHopper](https://arxiv.org/abs/2503.07519) and [OPST](https://arxiv.org/abs/2610.40409).
