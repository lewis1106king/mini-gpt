"""위키문헌 위키텍스트를 학습용 산문으로 정리한다."""

from __future__ import annotations

import html
import re
import unicodedata

import mwparserfromhell

# 작품 본문이 아닌 뒤쪽 구역.
_DROP_HEADINGS = ("라이선스", "저작권", "저작권 정보", "주석", "각주", "출처", "외부 링크")

_HANGUL_RE = re.compile(r"[가-힣]")
_TAG_RE = re.compile(r"<[^>]+>")
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_CATEGORY_RE = re.compile(r"\[\[분류:[^\]]*\]\]")
_FILE_RE = re.compile(r"\[\[(?:파일|File|Image|media):[^\]]*\]\]", re.IGNORECASE)
_LINK_RE = re.compile(r"\[\[([^\]]+)\]\]")
_EXT_LABELED_RE = re.compile(r"\[https?://[^\s\]]+\s+([^\]]+)\]")
_EXT_BARE_RE = re.compile(r"\[https?://[^\]]+\]")
_HEADING_RE = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$")
_WS_RE = re.compile(r"[^\S\n]+")
_BLANK_RE = re.compile(r"\n{3,}")

# 메타 링크는 본문이 아니다.
_DROP_LINK_PREFIXES = ("저자:", "위키문헌:", "틀:", "분류:", "파일:", "File:", "Image:")


def keep_in_corpus(ch: str) -> bool:
    """본문에 남길 글자. 가나·키릴·상자 그림·이모지는 지운다. 한자는 남긴다."""
    if ch in "\n\t ":
        return True
    o = ord(ch)
    if 0xAC00 <= o <= 0xD7A3:
        return True
    if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0xF900 <= o <= 0xFAFF:
        return True
    if 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0x0400 <= o <= 0x052F:
        return False
    if o < 127:
        return ch.isprintable()
    if ch in "·…―—–「」『』〈〉《》“”‘’、。・～〜•":
        return True
    if 0x2010 <= o <= 0x2027 or 0x2030 <= o <= 0x205E:
        return True
    if 0x3000 <= o <= 0x303F or 0xFF00 <= o <= 0xFFEF:
        return True
    return False


def _is_jamo(ch: str) -> bool:
    o = ord(ch)
    return (
        0x1100 <= o <= 0x11FF
        or 0x3130 <= o <= 0x318F
        or 0xA960 <= o <= 0xA97F
        or 0xD7B0 <= o <= 0xD7FF
    )


def _replace_link(match: re.Match[str]) -> str:
    inner = match.group(1)
    target, _, label = inner.partition("|")
    target = target.strip()
    if any(target.startswith(prefix) for prefix in _DROP_LINK_PREFIXES):
        return ""
    text = (label or target).strip()
    # 문단 링크의 앵커는 버린다.
    text = text.split("#", 1)[0]
    return text.strip()


def clean_wikitext(raw: str) -> str:
    """틀·분류·각주·라이선스 문구를 걷어 내고 NFC 산문을 돌려준다."""
    text = unicodedata.normalize("NFC", raw).replace("\ufeff", "")
    text = _COMMENT_RE.sub("", text)
    code = mwparserfromhell.parse(text)
    # 바깥 틀만 지운다. 안쪽 틀은 바깥 틀과 함께 사라진다.
    # 재귀로 모으면 부모가 먼저 지워진 뒤 자식 삭제가 실패한다.
    for template in list(code.filter_templates(recursive=False)):
        try:
            code.remove(template)
        except ValueError:
            continue
    for tag in list(code.filter_tags(recursive=False)):
        if str(tag.tag).strip().lower() in {"ref", "references"}:
            try:
                code.remove(tag)
            except ValueError:
                continue
    text = str(code)
    text = html.unescape(text)
    text = _TAG_RE.sub("", text)
    text = _CATEGORY_RE.sub("", text)
    text = _FILE_RE.sub("", text)
    text = _EXT_LABELED_RE.sub(r"\1", text)
    text = _EXT_BARE_RE.sub("", text)
    text = _LINK_RE.sub(_replace_link, text)
    text = text.replace("'''", "").replace("''", "")
    text = text.replace("__TOC__", "").replace("__NOTOC__", "").replace("__목차__", "")

    kept: list[str] = []
    for line in text.splitlines():
        heading = _HEADING_RE.match(line.strip())
        if heading:
            title = heading.group(2).strip()
            if any(title.startswith(name) for name in _DROP_HEADINGS):
                break
            if title:
                kept.append(title)
            continue
        kept.append(line)
    text = "\n".join(kept)
    text = "".join(ch for ch in text if keep_in_corpus(ch) and not _is_jamo(ch))
    text = _WS_RE.sub(" ", text)
    text = _BLANK_RE.sub("\n\n", text)
    return text.strip()


def hangul_ratio(text: str) -> float:
    visible = [ch for ch in text if not ch.isspace()]
    if not visible:
        return 0.0
    hangul = sum(1 for ch in visible if _HANGUL_RE.match(ch))
    return hangul / len(visible)
