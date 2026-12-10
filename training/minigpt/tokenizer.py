"""글자(음절) 단위 토크나이저.

토큰 하나가 눈에 보이는 글자 하나라서, 확률 막대와 어텐션이 그대로 읽힌다.
특수 토큰은 <unk>(드문 글자)와 <|endoftext|>(작품 경계) 둘이다.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

UNK = "<unk>"
EOT = "<|endoftext|>"


def _blocked(ch: str) -> bool:
    code = ord(ch)
    return 0x3040 <= code <= 0x30FF or 0x31F0 <= code <= 0x31FF or 0x0400 <= code <= 0x052F


def _min_count_for(ch: str, base: int) -> int:
    """한자는 자주 나오는 것만 어휘에 둔다. 드문 한자·기호는 <unk>."""
    code = ord(ch)
    if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or 0xF900 <= code <= 0xFAFF:
        return max(base, 40)
    if 0xAC00 <= code <= 0xD7A3 or ch in " \n":
        return base
    return max(base, 8)


class CharTokenizer:
    def __init__(self, itos: list[str]):
        if UNK not in itos or EOT not in itos:
            raise ValueError("itos에는 <unk>와 <|endoftext|>가 있어야 한다")
        self.itos = list(itos)
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}
        self.unk_id = self.stoi[UNK]
        self.eot_id = self.stoi[EOT]

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, text: str, vocab_size: int = 2000, min_count: int = 5) -> "CharTokenizer":
        """빈도 상위 글자만 남긴다. 5회 미만은 <unk>가 된다."""
        if vocab_size < 3:
            raise ValueError("vocab_size는 특수 토큰을 포함해 3 이상")
        body = text.replace(EOT, "")
        counts = Counter(ch for ch in body if ch != "\r")
        ranked = sorted(
            ((ch, n) for ch, n in counts.items() if not _blocked(ch) and n >= _min_count_for(ch, min_count)),
            key=lambda item: (-item[1], item[0]),
        )
        keep = [ch for ch, _ in ranked[: vocab_size - 2]]
        return cls([UNK, EOT, *keep])

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        parts = text.split(EOT)
        for index, part in enumerate(parts):
            for ch in part:
                if ch == "\r":
                    continue
                ids.append(self.stoi.get(ch, self.unk_id))
            if index < len(parts) - 1:
                ids.append(self.eot_id)
        return ids

    def decode(self, ids: list[int], unk_char: str = "□") -> str:
        pieces: list[str] = []
        for idx in ids:
            if idx < 0 or idx >= len(self.itos):
                pieces.append(unk_char)
                continue
            tok = self.itos[idx]
            if tok == EOT:
                pieces.append("\n\n")
            elif tok == UNK:
                pieces.append(unk_char)
            else:
                pieces.append(tok)
        return "".join(pieces)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "itos": self.itos,
            "special": {"unk": self.unk_id, "eot": self.eot_id},
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload["itos"])
