import hashlib
from collections import Counter
from typing import List

from drqa.tokenizer import Tokenizer


class FeatureExtractor:
    """
    提取 Unigram 和 Bigram，并使用 Hashing Trick
    将特征映射到固定维度的向量空间。
    """

    def __init__(
        self,
        n_features: int = 2 ** 16,
        use_unigram: bool = True,
        use_bigram: bool = True
    ):

        if n_features <= 0:
            raise ValueError("n_features must be positive")

        self.n_features = n_features
        self.use_unigram = use_unigram
        self.use_bigram = use_bigram

        self.tokenizer = Tokenizer()

    def extract(self, text: str) -> List[str]:

        tokens = self.tokenizer.tokenize(text)

        features = []

        if self.use_unigram:
            features.extend(tokens)

        if self.use_bigram:

            bigrams = [
                f"{tokens[i]}_{tokens[i + 1]}"
                for i in range(len(tokens) - 1)
            ]

            features.extend(bigrams)

        return features

    def hash_feature(self, feature: str) -> int:
        """
        使用 Blake2b 实现稳定哈希。

        注意：
        这是教学实现，论文中的 DrQA 使用
        MurmurHash3。
        """

        digest = hashlib.blake2b(
            feature.encode("utf-8"),
            digest_size=8
        ).digest()

        hash_value = int.from_bytes(
            digest,
            byteorder="little",
            signed=False
        )

        return hash_value % self.n_features

    def transform(self, text: str) -> Counter:
        """
        将文本转换为稀疏哈希特征计数。

        返回：
        {
            feature_id: count
        }
        """

        features = self.extract(text)

        hashed_features = [
            self.hash_feature(feature)
            for feature in features
        ]

        return Counter(hashed_features)
