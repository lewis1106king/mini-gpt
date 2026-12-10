from minigpt.tokenizer import UNK, CharTokenizer


def test_roundtrip_korean():
    text = "나는 어릴 적에 시골에 살았다.\n봄이 오면 진달래가 피었다."
    tok = CharTokenizer.build(text * 10, vocab_size=200, min_count=1)
    assert tok.decode(tok.encode(text), unk_char="") == text


def test_unk_and_eot():
    tok = CharTokenizer.build("가나다라마바사아자차" * 5, vocab_size=12, min_count=1)
    ids = tok.encode("가X<|endoftext|>나")
    assert tok.unk_id in ids
    assert tok.eot_id in ids
    assert tok.itos[0] == UNK
    decoded = tok.decode(ids)
    assert "가" in decoded and "나" in decoded


def test_min_count_drops_rare():
    text = "가" * 10 + "나"
    tok = CharTokenizer.build(text, vocab_size=50, min_count=5)
    assert "가" in tok.stoi
    assert "나" not in tok.stoi
    assert tok.encode("나") == [tok.unk_id]


def test_kana_is_dropped():
    text = "가나다라마바사아" * 3 + "ねねねねね"
    tok = CharTokenizer.build(text, vocab_size=30, min_count=1)
    assert "ね" not in tok.stoi
    assert tok.encode("ね") == [tok.unk_id]


def test_save_load(tmp_path):
    tok = CharTokenizer.build("한글 테스트 " * 20, vocab_size=30, min_count=1)
    path = tmp_path / "vocab.json"
    tok.save(path)
    again = CharTokenizer.load(path)
    assert again.itos == tok.itos
    assert again.encode("한글") == tok.encode("한글")
