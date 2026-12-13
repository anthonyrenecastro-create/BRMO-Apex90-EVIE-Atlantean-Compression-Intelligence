from tokenizer import EOS_ID, VOCAB_SIZE, ByteTokenizer


def test_vocab_and_eos():
    assert VOCAB_SIZE == 257
    assert EOS_ID == 256


def test_roundtrip_ascii_and_unicode():
    tok = ByteTokenizer()
    for text in ["hello", "The capital of France is", "café — 1847", ""]:
        ids = tok.encode(text)
        assert ids[-1] == EOS_ID
        assert tok.decode(ids) == text


def test_encode_without_eos():
    tok = ByteTokenizer()
    assert tok.encode("ab", add_eos=False) == [97, 98]
