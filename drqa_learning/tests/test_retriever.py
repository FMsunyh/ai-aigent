import pytest

from drqa.retriever import Retriever


@pytest.fixture
def documents():

    return [
        {
            "id": 1,
            "text": "Python is a programming language"
        },
        {
            "id": 2,
            "text": "FastAPI is a Python web framework"
        },
        {
            "id": 3,
            "text": "Machine learning uses algorithms"
        },
        {
            "id": 4,
            "text": "Deep learning is a branch of machine learning"
        },
        {
            "id": 5,
            "text": "Django is another Python web framework"
        }
    ]


def test_retriever_search(documents):

    retriever = Retriever()

    retriever.index(documents)

    results = retriever.search(
        "Python web framework",
        top_k=3
    )

    assert len(results) > 0

    assert results[0]["id"] == 2

    assert results[0]["score"] > 0


def test_top_k(documents):

    retriever = Retriever()

    retriever.index(documents)

    results = retriever.search(
        "Python",
        top_k=2
    )

    assert len(results) <= 2


def test_unknown_query(documents):

    retriever = Retriever()

    retriever.index(documents)

    results = retriever.search(
        "quantum spacecraft"
    )

    assert results == []


def test_without_index():

    retriever = Retriever()

    with pytest.raises(RuntimeError):

        retriever.search("Python")


def test_empty_documents():

    retriever = Retriever()

    with pytest.raises(ValueError):

        retriever.index([])
