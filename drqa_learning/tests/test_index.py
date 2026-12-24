from drqa.index import InvertedIndex


def test_add_document():

    index = InvertedIndex()

    index.add_document(
        1,
        {
            100: 0.5,
            200: 0.8
        }
    )

    index.add_document(
        2,
        {
            100: 0.3,
            300: 0.9
        }
    )

    assert index.get_postings(100) == {1, 2}

    assert index.get_postings(200) == {1}

    assert index.get_postings(300) == {2}


def test_search():

    index = InvertedIndex()

    index.add_document(
        1,
        {100: 0.5}
    )

    index.add_document(
        2,
        {200: 0.8}
    )

    result = index.search({
        100: 1.0
    })

    assert result == {1}
