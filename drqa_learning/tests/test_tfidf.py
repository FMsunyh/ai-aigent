from collections import Counter

from drqa.tfidf import TfidfVectorizer


def test_fit():

    documents = [
        Counter({1: 2, 2: 1}),
        Counter({1: 1, 3: 2}),
        Counter({2: 1, 3: 1})
    ]

    vectorizer = TfidfVectorizer()

    vectorizer.fit(documents)

    assert len(vectorizer.idf) == 3


def test_idf():

    documents = [
        Counter({1: 1}),
        Counter({1: 1}),
        Counter({2: 1})
    ]

    vectorizer = TfidfVectorizer()

    vectorizer.fit(documents)

    # 特征 2 只出现在一篇文档中，
    # 比出现在两篇文档中的特征 1 更稀有。
    assert vectorizer.idf[2] > vectorizer.idf[1]


def test_transform():

    documents = [
        Counter({1: 2, 2: 1}),
        Counter({1: 1, 3: 1})
    ]

    vectorizer = TfidfVectorizer()

    vectorizer.fit(documents)

    vector = vectorizer.transform(
        Counter({1: 2, 2: 1})
    )

    assert 1 in vector
    assert 2 in vector

    assert vector[1] > 0
