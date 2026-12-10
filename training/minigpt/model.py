"""GPT-2 스타일 디코더. pre-LayerNorm, 가중치 공유.

    토큰 임베딩 + 위치 임베딩
      → [LayerNorm → 인과 어텐션 → 잔차
         LayerNorm → MLP(4×, GELU) → 잔차] × N
      → LayerNorm → 출력 (임베딩과 같은 가중치)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from minigpt.attention import manual_attention, sdpa_attention


@dataclass
class GPTConfig:
    vocab_size: int = 2000
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 288
    dropout: float = 0.2


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd는 n_head로 나누어떨어져야 한다")
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout
        # Q, K, V를 한 번에 사영한다.
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)

    def forward(self, x: torch.Tensor, return_attn: bool, use_sdpa: bool):
        b, t, c = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        weights = None
        if use_sdpa and not return_attn:
            y = sdpa_attention(q, k, v, self.dropout, self.training)
        else:
            y, weights = manual_attention(q, k, v, self.dropout, self.training)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        y = self.c_proj(y)
        y = F.dropout(y, p=self.dropout, training=self.training)
        return y, weights


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = config.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = F.gelu(x)
        x = self.c_proj(x)
        return F.dropout(x, p=self.dropout, training=self.training)


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor, return_attn: bool, use_sdpa: bool):
        a, weights = self.attn(self.ln_1(x), return_attn=return_attn, use_sdpa=use_sdpa)
        x = x + a
        x = x + self.mlp(self.ln_2(x))
        return x, weights


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.apply(self._init_weights)
        for name, param in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        return_attn: bool = False,
        use_sdpa: bool | None = None,
    ):
        b, t = idx.shape
        if t > self.config.block_size:
            raise ValueError(f"문맥 길이 {t}가 block_size {self.config.block_size}보다 길다")
        if use_sdpa is None:
            use_sdpa = not return_attn
        pos = torch.arange(t, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos)[None, :, :])
        attns: list[torch.Tensor] = []
        for block in self.blocks:
            x, weights = block(x, return_attn=return_attn, use_sdpa=use_sdpa)
            if return_attn:
                attns.append(weights)
        x = self.ln_f(x)
        # 출력층은 토큰 임베딩과 같은 가중치를 쓴다. 따로 두면 옵티마이저가 두 번 밟는다.
        logits = F.linear(x, self.wte.weight)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss, attns

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int = 40,
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            logits, _, _ = self(idx_cond, return_attn=False, use_sdpa=True)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k > 0:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class OnnxWrapper(nn.Module):
    """ONNX로 내보낼 때 로짓과 레이어별 어텐션을 각각 출력으로 돌려준다."""

    def __init__(self, model: GPT):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor):
        logits, _, attns = self.model(input_ids, return_attn=True, use_sdpa=False)
        return (logits, *attns)
