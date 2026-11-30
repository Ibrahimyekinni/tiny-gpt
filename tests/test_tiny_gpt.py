import argparse
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tiny_gpt  # noqa: E402

TEXT = ("To be, or not to be, that is the question:\n"
        "Whether 'tis nobler in the mind to suffer\n") * 50


@pytest.fixture
def data_file(tmp_path):
    p = tmp_path / "input.txt"
    p.write_text(TEXT, encoding="utf-8")
    return str(p)


def small_args(data, out, seed=0, steps=5):
    return argparse.Namespace(
        data=data, steps=steps, batch=4, block=16, dim=32, layers=2, heads=2,
        dropout=0.1, lr=3e-3, wd=0.1, warmup=2, val_frac=0.1, eval_every=1000,
        top_k=5, seed=seed, device="cpu", out=out,
    )


def test_split_is_contiguous_and_disjoint(data_file):
    train, val, chars = tiny_gpt.load_data(data_file, val_frac=0.1)
    assert len(train) + len(val) == len(TEXT)
    # validation is the tail of the text, so no character position is in both splits
    stoi = {c: i for i, c in enumerate(chars)}
    encoded = torch.tensor([stoi[c] for c in TEXT])
    assert torch.equal(torch.cat([train, val]), encoded)
    assert torch.equal(val, encoded[len(train):])


def test_targets_are_inputs_shifted_by_one():
    data = torch.arange(100)
    gen = torch.Generator().manual_seed(0)
    x, y = tiny_gpt.get_batch(data, block=8, batch=3, device="cpu", gen=gen)
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert torch.equal(y, x + 1)


def test_attention_is_causal():
    torch.manual_seed(0)
    model = tiny_gpt.TinyGPT(vocab=20, block=16, dim=32, layers=2, heads=2, dropout=0.0).eval()
    a = torch.randint(0, 20, (1, 16))
    b = a.clone()
    b[0, 10:] = (b[0, 10:] + 1) % 20  # change only future tokens
    la, _ = model(a)
    lb, _ = model(b)
    # logits for positions before the change must be identical
    assert torch.allclose(la[0, :10], lb[0, :10], atol=1e-6)
    assert not torch.allclose(la[0, 10:], lb[0, 10:])


def test_weight_tying():
    model = tiny_gpt.TinyGPT(vocab=20, block=16, dim=32, layers=1, heads=2, dropout=0.0)
    assert model.head.weight.data_ptr() == model.tok.weight.data_ptr()


def test_lr_schedule_warmup_peak_and_floor():
    max_lr, warmup, total = 1e-3, 10, 100
    assert tiny_gpt.lr_at(0, max_lr, warmup, total) == pytest.approx(max_lr / warmup)
    assert tiny_gpt.lr_at(warmup, max_lr, warmup, total) == pytest.approx(max_lr)
    assert tiny_gpt.lr_at(total, max_lr, warmup, total) == pytest.approx(0.1 * max_lr)
    lrs = [tiny_gpt.lr_at(s, max_lr, warmup, total) for s in range(warmup, total + 1)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))  # monotone decay after warmup


def test_no_weight_decay_on_1d_params():
    model = tiny_gpt.TinyGPT(vocab=20, block=16, dim=32, layers=1, heads=2, dropout=0.0)
    opt = tiny_gpt.make_optimizer(model, lr=1e-3, wd=0.1)
    decay, no_decay = opt.param_groups
    assert all(p.dim() >= 2 for p in decay["params"])
    assert all(p.dim() < 2 for p in no_decay["params"])
    assert no_decay["weight_decay"] == 0.0


def test_initial_loss_near_uniform():
    torch.manual_seed(0)
    model = tiny_gpt.TinyGPT(vocab=65, block=16, dim=32, layers=2, heads=2, dropout=0.0).eval()
    x = torch.randint(0, 65, (8, 16))
    y = torch.randint(0, 65, (8, 16))
    _, loss = model(x, y)
    assert abs(loss.item() - math.log(65)) < 0.2


def test_same_seed_gives_identical_weights(data_file, tmp_path):
    out1, out2 = str(tmp_path / "a.pt"), str(tmp_path / "b.pt")
    tiny_gpt.train(small_args(data_file, out1, seed=7))
    tiny_gpt.train(small_args(data_file, out2, seed=7))
    s1 = torch.load(out1, weights_only=False)["model"]
    s2 = torch.load(out2, weights_only=False)["model"]
    assert s1.keys() == s2.keys()
    assert all(torch.equal(s1[k], s2[k]) for k in s1)


def test_different_seed_gives_different_weights(data_file, tmp_path):
    out1, out2 = str(tmp_path / "a.pt"), str(tmp_path / "b.pt")
    tiny_gpt.train(small_args(data_file, out1, seed=1))
    tiny_gpt.train(small_args(data_file, out2, seed=2))
    s1 = torch.load(out1, weights_only=False)["model"]
    s2 = torch.load(out2, weights_only=False)["model"]
    assert not all(torch.equal(s1[k], s2[k]) for k in s1)
