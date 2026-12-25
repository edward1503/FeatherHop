"""Fast tests on a tiny random BERT. Nothing is downloaded and no GPU is needed."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import BertConfig, BertModel, BertTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from featherhop import FrozenEncoder, FeatherHop, MultiHopRetriever  # noqa: E402
from featherhop.data import Question  # noqa: E402
from featherhop.loss import assign_branches, set_covering_loss  # noqa: E402
from featherhop.metrics import recall_and_coverage  # noqa: E402
from featherhop.states import next_state  # noqa: E402

WORDS = "who directed the film dune born in paris is a city nolan inception london of and what where".split()
D = 32


@pytest.fixture
def tokenizer(tmp_path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]), encoding="utf-8")
    return BertTokenizerFast(vocab_file=str(vocab))


def backbone():
    torch.manual_seed(0)
    return BertModel(BertConfig(vocab_size=5 + len(WORDS), hidden_size=D, num_hidden_layers=4, num_attention_heads=4,
                                intermediate_size=64)).eval()


def make_model(tokenizer, **kwargs):
    return FeatherHop(backbone(), tokenizer, fork_layer=2, lora_r=4, max_len=64, max_len_query=16, **kwargs).eval()


def test_without_lora_every_branch_equals_the_frozen_encoder(tokenizer):
    model = make_model(tokenizer, init_b_std=0.0)
    questions, histories = ["who directed dune", "where is paris"], [["nolan directed the film"], ["paris is a city"]]
    expected = FrozenEncoder(backbone(), tokenizer).encode_queries([f"{q} [SEP] {h[0]}" for q, h in zip(questions, histories)])
    with torch.no_grad():
        got = model(questions, histories, F.normalize(torch.randn(2, D), dim=-1))["queries"]
    for branch in range(3):
        torch.testing.assert_close(got[:, branch], expected, atol=1e-5, rtol=0)


def test_first_hop_keeps_q0_and_offsets_stay_in_range(tokenizer):
    q0 = F.normalize(torch.randn(2, D), dim=-1)
    out = make_model(tokenizer, init_b_std=0.1)(["who directed dune", "where is paris"], [[], []], q0)
    torch.testing.assert_close(out["queries"][:, 0], q0)
    assert not torch.allclose(out["queries"][:, 1], out["queries"][:, 2])
    assert (out["offsets"][:, 0] == 0).all()
    assert ((out["offsets"][:, 1:] < 0) & (out["offsets"][:, 1:] > -0.2)).all()


def test_only_the_adapter_gets_gradients(tokenizer):
    model = make_model(tokenizer, init_b_std=0.01).train()
    out = model(["who directed dune", "where is paris"], [["nolan"], ["paris is a city"]],
                F.normalize(torch.randn(2, D), dim=-1), F.normalize(torch.randn(2, 1, D), dim=-1))
    cands = F.normalize(torch.randn(2, 6, D), dim=-1)
    target = torch.zeros(2, 6, dtype=torch.bool)
    target[:, :3] = True  # three targets, so every branch is trained
    single_hop = torch.tensor([False, True])
    set_covering_loss(out, cands, target, torch.zeros_like(target), cands, torch.ones(2), single_hop)["total"].backward()
    trained = set(model.adapter_state_dict())
    for name, p in model.named_parameters():
        assert (p.grad is not None) == (name in trained), name


def test_adapter_round_trip_and_strict_loading(tokenizer, tmp_path):
    a, b = make_model(tokenizer, init_b_std=0.1), make_model(tokenizer)
    torch.save(a.adapter_state_dict(), tmp_path / "a.pt")
    b.load_adapter(str(tmp_path / "a.pt"))
    q0 = F.normalize(torch.randn(1, D), dim=-1)
    torch.testing.assert_close(a(["who is nolan"], [[]], q0)["queries"], b(["who is nolan"], [[]], q0)["queries"])
    torch.save({"wrong": torch.zeros(1)}, tmp_path / "b.pt")
    with pytest.raises(ValueError, match="does not match"):
        b.load_adapter(str(tmp_path / "b.pt"))


def test_targets_get_different_branches():
    scores = torch.tensor([[0.90, 0.89], [0.80, 0.10], [0.20, 0.30]])
    assert assign_branches(scores, [0, 1], [0, 1, 2]) == [(1, 0), (0, 1)]


def test_loss_pulls_two_branches_to_two_targets():
    cands = torch.eye(8).unsqueeze(0)
    target = torch.zeros(1, 8, dtype=torch.bool)
    target[0, :2] = True
    torch.manual_seed(0)
    raw = torch.randn(1, 3, 8, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=0.05)
    for _ in range(300):
        out = {"queries": F.normalize(raw, dim=-1), "offsets": torch.zeros(1, 3), "halt_logit": torch.zeros(1),
               "first_hop": torch.tensor([False])}
        loss = set_covering_loss(out, cands, target, torch.zeros_like(target), cands, torch.zeros(1),
                                 torch.tensor([False]))["total"]
        opt.zero_grad()
        loss.backward()
        opt.step()
    best = F.normalize(raw, dim=-1)[0, :, :2].amax(0)
    assert (best > 0.95).all()


def test_search_never_repeats_a_passage_and_records_the_path(tokenizer):
    model = make_model(tokenizer, init_b_std=0.1)
    passages = [{"title": t, "text": f"{t} is a city"} for t in WORDS[:10]]
    retriever = MultiHopRetriever(model, FrozenEncoder(backbone(), tokenizer), passages)
    for result in retriever.search(["who directed dune", "where is paris"], max_hops=3, beams=2, top_k=8):
        assert len(result.rows) == len(set(result.rows)) == 8
        paths = [[h.row for h in result.trace if h.beam == b] for b in (0, 1)]
        assert all(len(p) == len(set(p)) == 3 for p in paths)
        assert result.rows[:3] == paths[0]
        first = [h for h in result.trace if h.hop == 1]
        assert first[0].branch != first[1].branch and first[0].row != first[1].row


def test_halting_after_one_hop_returns_the_plain_ranking(tokenizer):
    encoder = FrozenEncoder(backbone(), tokenizer)
    retriever = MultiHopRetriever(make_model(tokenizer), encoder, [{"title": t, "text": t} for t in WORDS[:10]])
    result = retriever.search(["where is paris"], halt_tau=0.0, top_k=5)[0]
    plain = (encoder.encode_queries(["where is paris"]) @ retriever.doc_vecs.T).topk(5).indices[0].tolist()
    assert result.rows == plain and result.hops_used == 1


def test_next_state_unlocks_targets_by_dependency():
    q = Question("x", "q", gold=[10, 11, 12], depends_on=[[], [], [0, 1]])
    vecs = torch.randn(3, D)
    assert next_state(q, vecs[0], vecs, []).targets == [10, 11]
    assert next_state(q, vecs[0], vecs, [10, 99]).targets == [11]
    last = next_state(q, vecs[0], vecs, [10, 11])
    assert last.targets == [12] and last.last_hop
    assert next_state(q, vecs[0], vecs, [10, 11, 12]) is None


def test_metrics():
    assert recall_and_coverage([[1, 2, 3], [4, 5, 6]], [[1, 2], [4, 9]], 3) == (75.0, 50.0)
