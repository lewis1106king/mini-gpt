from data.clean import clean_wikitext, hangul_ratio


SAMPLE = """{{머리말
 |제목 = 봄봄
 |저자 = [[저자:김유정|김유정]]
}}
{{위키백과|봄봄}}
“장인님! 인제 저…….”

내가 이렇게 말했다.

== 라이선스 ==
{{PD-old-70}}
[[분류:단편소설]]
"""


def test_clean_drops_template_license_and_category():
    text = clean_wikitext(SAMPLE)
    assert text.startswith("“장인님!")
    assert "PD-old-70" not in text
    assert "분류" not in text
    assert "위키백과" not in text
    assert "라이선스" not in text
    assert "김유정" not in text
    assert hangul_ratio(text) > 0.5


def test_link_and_heading_kept_as_prose():
    raw = "== 1장 ==\n[[서울]]에서 [[저자:홍길동|홍길동]]을 만났다.\n<ref>각주</ref>"
    text = clean_wikitext(raw)
    assert "1장" in text
    assert "서울" in text
    assert "홍길동" not in text
    assert "각주" not in text
