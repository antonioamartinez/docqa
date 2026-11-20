from docqa.text import split_sentences, tokenize


def test_tokenize_drops_stopwords_and_normalizes_plurals():
    assert tokenize("How do the Docstrings work?") == ["docstring", "work"]


def test_tokenize_keeps_identifiers():
    assert "__exit__" in tokenize("What does __exit__ return?")


def test_split_sentences_basic():
    assert split_sentences("One thing. Two things!  Three?") == [
        "One thing.",
        "Two things!",
        "Three?",
    ]


def test_split_sentences_keeps_inline_numbered_list_together():
    text = (
        "Group imports in this order: 1. Standard library. 2. Third party. Then add a blank line."
    )
    assert split_sentences(text) == [
        "Group imports in this order: 1. Standard library. 2. Third party.",
        "Then add a blank line.",
    ]


def test_split_sentences_empty():
    assert split_sentences("   ") == []
