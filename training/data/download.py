"""candidates.json에 있는 한국어 위키문헌 작품을 API로 받는다.

덤프(kowikisource-latest-pages-articles.xml.bz2) 전체를 스트리밍하는 대신,
후보 목록의 제목만 MediaWiki API로 가져온다. 원문 덤프는 저장소에 넣지 않는다.
`--dump`는 덤프 URL을 안내하고, 같은 정제 파이프라인으로 이어진다.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from data.authors import PROSE_AUTHORS, USER_AGENT, WIKISOURCE_API

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "data" / "candidates.json"
RAW_PATH = ROOT / "data" / "raw" / "pages.jsonl"
DUMP_URL = "https://dumps.wikimedia.org/kowikisource/latest/kowikisource-latest-pages-articles.xml.bz2"


def load_candidates(authors: set[str] | None) -> list[dict]:
    rows = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    if authors is None:
        return rows
    return [row for row in rows if row["author"] in authors]


def _post(params: dict) -> dict:
    data = urllib.parse.urlencode(params).encode()
    req = urllib.request.Request(
        WIKISOURCE_API,
        data=data,
        headers={"User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_batch(titles: list[str]) -> dict[str, str]:
    """제목 → 위키텍스트. 넘겨받기(redirect)는 요청한 제목으로 되돌린다."""
    payload = _post(
        {
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "prop": "revisions",
            "rvprop": "content",
            "rvslots": "main",
            "redirects": "1",
            "titles": "|".join(titles),
        }
    )
    redirect_to: dict[str, str] = {}
    for item in payload.get("query", {}).get("redirects", []):
        redirect_to[item["to"]] = item["from"]
    found: dict[str, str] = {}
    for page in payload.get("query", {}).get("pages", []):
        if page.get("missing"):
            continue
        revs = page.get("revisions") or []
        if not revs:
            continue
        content = revs[0].get("slots", {}).get("main", {}).get("content") or ""
        title = page["title"]
        key = redirect_to.get(title, title)
        found[key] = content
    return found


def download(authors: set[str] | None, batch_size: int = 12) -> None:
    rows = load_candidates(authors)
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if RAW_PATH.exists():
        with RAW_PATH.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    done.add(json.loads(line)["title"])
    pending = [row for row in rows if row["title"] not in done]
    print(f"candidates {len(rows)}  already {len(done)}  pending {len(pending)}")
    missing: list[str] = []
    with RAW_PATH.open("a", encoding="utf-8") as handle:
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            titles = [row["title"] for row in batch]
            found: dict[str, str] = {}
            for attempt in range(4):
                try:
                    found = fetch_batch(titles)
                    break
                except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                    wait = 2 ** attempt
                    print(f"retry in {wait}s ({exc})")
                    time.sleep(wait)
            by_title = {row["title"]: row for row in batch}
            for title in titles:
                text = found.get(title)
                if not text:
                    missing.append(title)
                    continue
                row = by_title[title]
                handle.write(
                    json.dumps(
                        {
                            "title": title,
                            "author": row["author"],
                            "wikitext": text,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            handle.flush()
            print(f"saved {min(start + batch_size, len(pending))}/{len(pending)}")
            time.sleep(0.35)
    if missing:
        print(f"missing {len(missing)}")
        for title in missing:
            print(" -", title)


def main() -> None:
    parser = argparse.ArgumentParser(description="위키문헌 후보 작품을 받는다")
    parser.add_argument(
        "--authors",
        choices=("prose", "all"),
        default="prose",
        help="prose=소설 11명(기본), all=candidates.json 전체",
    )
    parser.add_argument("--dump", action="store_true", help="덤프 URL만 출력한다")
    args = parser.parse_args()
    if args.dump:
        print(DUMP_URL)
        print("기본 경로는 후보 제목만 API로 받는다. 덤프 파일은 저장소에 커밋하지 않는다.")
        return
    authors = set(PROSE_AUTHORS) if args.authors == "prose" else None
    download(authors)


if __name__ == "__main__":
    main()
