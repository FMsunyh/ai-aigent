from drqa.tokenizer import Tokenizer


def test_tokenize():

    tokenizer = Tokenizer()

    result = tokenizer.tokenize(
        "Python is a Programming Language!"
    )

    assert result == [
        "python",
        "is",
        "a",
        "programming",
        "language"
    ]


def test_empty_text():

    tokenizer = Tokenizer()

    assert tokenizer.tokenize("") == []


def test_non_string():

    tokenizer = Tokenizer()

    try:
        tokenizer.tokenize(123)
        assert False
    except TypeError:
        assert True
