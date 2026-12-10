"""소설 코퍼스에 쓰는 작가.

사망 연도는 널리 알려진 전기 연도이며, 최종 목록은 sources.csv로 한 번 더 확인한다.
저작권법상 사망 다음 해 1월 1일부터 70년이 지난 작가(2026년 기준 1955년 이전 사망)만 둔다.
"""

from __future__ import annotations

# 산문(소설) 기본 코퍼스. SPEC 5.2의 11명.
PROSE_AUTHORS: dict[str, int] = {
    "김동인": 1951,
    "나도향": 1926,
    "현진건": 1943,
    "이광수": 1950,
    "이효석": 1942,
    "최서해": 1932,
    "김유정": 1937,
    "채만식": 1950,
    "강경애": 1944,
    "이해조": 1927,
    "이인직": 1916,
}

PD_TEMPLATE = "PD-old-70"

WIKISOURCE_WIKI = "https://ko.wikisource.org/wiki/"
WIKISOURCE_API = "https://ko.wikisource.org/w/api.php"
USER_AGENT = "mini-gpt/0.1 (educational; https://github.com/lewis1106king/mini-gpt)"
