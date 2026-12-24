from drqa.feature import FeatureExtractor


def test_unigram_bigram():

    extractor = FeatureExtractor()

    result = extractor.extract("python web framework")

    assert "python" in result
    assert "web" in result
    assert "framework" in result

    assert "python_web" in result
    assert "web_framework" in result


def test_hash_feature():

    extractor = FeatureExtractor(n_features=1024)

    hash_a = extractor.hash_feature("python")

    hash_b = extractor.hash_feature("python")

    assert hash_a == hash_b

    assert 0 <= hash_a < 1024


def test_transform():

    extractor = FeatureExtractor()

    result = extractor.transform(
        "python python web"
    )

    assert isinstance(result, dict)

    assert sum(result.values()) == 5
