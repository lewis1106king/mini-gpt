"""받은 위키텍스트를 정제하고 작품 단위로 train/val을 나눈다.

같은 작품이 양쪽에 섞이지 않는다. 시드는 1337.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import urllib.parse
from pathlib import Path

from data.authors import PD_TEMPLATE, PROSE_AUTHORS, WIKISOURCE_WIKI
from data.clean import clean_wikitext, hangul_ratio

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "pages.jsonl"
OUT_DIR = ROOT / "data" / "processed"
EOT = "<|endoftext|>"


def prepare(min_chars: int = 300, min_hangul: float = 0.5, seed: int = 1337) -> None:
    if not RAW_PATH.exists():
        raise SystemExit("raw pages가 없다. 먼저 python data/download.py 를 실행한다.")
    pages = []
    with RAW_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                pages.append(json.loads(line))

    kept: list[dict] = []
    rejected: list[dict] = []
    for page in pages:
        text = clean_wikitext(page["wikitext"])
        chars = len(text)
        ratio = hangul_ratio(text)
        death = PROSE_AUTHORS.get(page["author"], "")
        record = {
            "title": page["title"],
            "author": page["author"],
            "author_death_year": death,
            "pd_template": PD_TEMPLATE,
            "chars": chars,
            "hangul_ratio": f"{ratio:.4f}",
            "url": WIKISOURCE_WIKI + urllib.parse.quote(page["title"].replace(" ", "_"), safe="/:_()"),
        }
        if chars < min_chars or ratio < min_hangul:
            record["reason"] = "short" if chars < min_chars else "hangul_ratio"
            rejected.append(record)
            continue
        record["text"] = text
        kept.append(record)

    rng = random.Random(seed)
    rng.shuffle(kept)
    n_val = max(1, round(len(kept) * 0.1)) if len(kept) >= 10 else max(1, len(kept) // 10)
    val_ids = {id(row) for row in kept[:n_val]}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_parts: list[str] = []
    val_parts: list[str] = []
    source_rows: list[dict] = []
    for row in kept:
        split = "val" if id(row) in val_ids else "train"
        (val_parts if split == "val" else train_parts).append(row["text"])
        source_rows.append({k: v for k, v in row.items() if k != "text"} | {"split": split})

    def dump(parts: list[str]) -> str:
        return f"\n\n{EOT}\n\n".join(parts).strip() + "\n"

    (OUT_DIR / "train.txt").write_text(dump(train_parts), encoding="utf-8")
    (OUT_DIR / "val.txt").write_text(dump(val_parts), encoding="utf-8")

    fieldnames = [
        "title",
        "author",
        "author_death_year",
        "pd_template",
        "chars",
        "hangul_ratio",
        "url",
        "split",
    ]
    with (ROOT / "data" / "sources.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in sorted(source_rows, key=lambda r: (r["author"], r["title"])):
            writer.writerow(row)

    with (OUT_DIR / "rejected.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["title", "author", "chars", "hangul_ratio", "reason", "url"],
        )
        writer.writeheader()
        writer.writerows(rejected)

    summary = {
        "works": len(source_rows),
        "rejected": len(rejected),
        "train_works": sum(1 for r in source_rows if r["split"] == "train"),
        "val_works": sum(1 for r in source_rows if r["split"] == "val"),
        "train_chars": sum(len(p) for p in train_parts),
        "val_chars": sum(len(p) for p in val_parts),
        "authors": sorted({r["author"] for r in source_rows}),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="코퍼스 정제와 분할")
    parser.add_argument("--min-chars", type=int, default=300)
    parser.add_argument("--min-hangul", type=float, default=0.5)
    args = parser.parse_args()
    prepare(min_chars=args.min_chars, min_hangul=args.min_hangul)


if __name__ == "__main__":
    main()
