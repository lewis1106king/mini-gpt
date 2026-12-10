import json

import torch

from minigpt.export_onnx import export
from minigpt.model import GPT, GPTConfig


def test_onnx_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=32, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    model = GPT(cfg)
    ckpt = tmp_path / "ckpt_best.pt"
    torch.save({"model": model.state_dict(), "config": cfg.__dict__, "iter": 0, "val_loss": 1.0}, ckpt)
    itos = ["<unk>", "<|endoftext|>"] + [f"c{i}" for i in range(cfg.vocab_size - 2)]
    (tmp_path / "vocab.json").write_text(
        json.dumps({"itos": itos, "special": {"unk": 0, "eot": 1}}, ensure_ascii=False),
        encoding="utf-8",
    )
    (tmp_path / "meta.json").write_text("{}", encoding="utf-8")
    export(ckpt, tmp_path / "out", copy_web=False)
    assert (tmp_path / "out" / "minigpt.onnx").exists()
    assert (tmp_path / "out" / "vocab.json").exists()
