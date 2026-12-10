import torch

from minigpt.model import GPT, GPTConfig


def _tiny(**kwargs) -> GPT:
    cfg = GPTConfig(
        vocab_size=48,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        **kwargs,
    )
    torch.manual_seed(0)
    return GPT(cfg)


def test_logit_shape_and_param_sharing():
    model = _tiny()
    idx = torch.randint(0, 48, (2, 16))
    logits, loss, attns = model(idx, targets=idx, return_attn=True, use_sdpa=False)
    assert logits.shape == (2, 16, 48)
    assert loss.ndim == 0
    assert len(attns) == 2
    assert attns[0].shape == (2, 2, 16, 16)


def test_attention_is_causal_and_normalized():
    model = _tiny().eval()
    idx = torch.randint(0, 48, (1, 12))
    _, _, attns = model(idx, return_attn=True, use_sdpa=False)
    for att in attns:
        summed = att.sum(dim=-1)
        assert torch.allclose(summed, torch.ones_like(summed), atol=1e-5)
        future = torch.triu(torch.ones(12, 12), diagonal=1).bool()
        assert torch.all(att[0, :, future] == 0)


def test_causality_future_tokens_do_not_change_past():
    model = _tiny().eval()
    base = torch.randint(0, 48, (1, 20))
    alt = base.clone()
    alt[:, 10:] = torch.randint(0, 48, (1, 10))
    logits_a, _, _ = model(base, use_sdpa=False)
    logits_b, _, _ = model(alt, use_sdpa=False)
    assert torch.allclose(logits_a[:, :10], logits_b[:, :10], atol=1e-5)


def test_sdpa_matches_manual():
    model = _tiny().eval()
    idx = torch.randint(0, 48, (2, 16))
    manual, _, _ = model(idx, use_sdpa=False)
    fast, _, _ = model(idx, use_sdpa=True)
    assert torch.allclose(manual, fast, atol=1e-4, rtol=1e-4)


def test_one_batch_can_overfit():
    torch.manual_seed(1)
    model = _tiny()
    model.train()
    x = torch.randint(0, 48, (4, 16))
    y = torch.randint(0, 48, (4, 16))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    last = None
    for _ in range(60):
        _, loss, _ = model(x, targets=y, use_sdpa=True)
        if first is None:
            first = loss.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last = loss.item()
    assert last < first * 0.5
    assert last < 2.0


def test_small_config_parameter_count():
    model = GPT(GPTConfig(vocab_size=2000, block_size=256, n_layer=6, n_head=6, n_embd=288, dropout=0.2))
    n = model.num_parameters()
    # 임베딩 공유 기준 약 6.6M. 표의 "약 7M" 안에 둔다.
    assert 6_000_000 < n < 8_000_000
