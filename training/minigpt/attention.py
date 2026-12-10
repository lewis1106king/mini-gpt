"""인과 셀프 어텐션.

학습 때는 PyTorch SDPA를 쓸 수 있다. SDPA는 가중치를 돌려주지 않으므로
시각화·ONNX 경로는 softmax(QKᵀ / √d + 마스크)를 직접 계산한다.
eval 모드에서 두 경로의 출력은 같아야 한다.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def causal_mask(length: int, device: torch.device) -> torch.Tensor:
    """True면 그 자리를 볼 수 있다. 미래(윗삼각)는 False."""
    pos = torch.arange(length, device=device)
    return pos.view(1, length) <= pos.view(length, 1)


def manual_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout: float,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """q, k, v: (B, H, T, D) → (문맥, 어텐션 확률).

    돌려주는 확률은 드롭아웃 전 값이다. 행 합은 1이고 미래 칸은 0이다.
    """
    scale = 1.0 / math.sqrt(q.size(-1))
    att = (q @ k.transpose(-2, -1)) * scale
    allowed = causal_mask(q.size(-2), q.device)
    # fp16에서도 softmax가 NaN이 되지 않도록 유한한 음수를 쓴다.
    neg = torch.finfo(att.dtype).min
    att = att.masked_fill(~allowed.view(1, 1, q.size(-2), q.size(-2)), neg)
    att = torch.softmax(att, dim=-1)
    att = att.nan_to_num(0.0)
    dropped = F.dropout(att, p=dropout, training=training)
    return dropped @ v, att


def sdpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout: float,
    training: bool,
) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=None,
        dropout_p=dropout if training else 0.0,
        is_causal=True,
    )
