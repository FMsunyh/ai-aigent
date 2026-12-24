import math
from collections import Counter
from typing import Dict, List


class TfidfVectorizer:
    """
    简单 TF-IDF 向量化器。

    输入：
        每篇文档的哈希特征 Counter

    输出：
        稀疏 TF-IDF 向量
    """

    def __init__(self):

        self.idf: Dict[int, float] = {}

        self.n_documents = 0

    def fit(self, documents: List[Counter]):

        self.n_documents = len(documents)

        if self.n_documents == 0:
            raise ValueError("documents cannot be empty")

        document_frequency = Counter()

        for doc in documents:

            # 每个特征在一篇文档中只统计一次
            for feature_id in doc.keys():

                document_frequency[feature_id] += 1

        for feature_id, df in document_frequency.items():

            idf = math.log(
                (self.n_documents + 1) / (df + 1)
            ) + 1

            self.idf[feature_id] = idf

        return self

    def transform(self, document: Counter) -> Dict[int, float]:

        if self.n_documents == 0:
            raise RuntimeError("Please fit the vectorizer first")

        total_features = sum(document.values())

        if total_features == 0:
            return {}

        vector = {}

        for feature_id, count in document.items():

            tf = count / total_features

            idf = self.idf.get(feature_id, 0.0)

            vector[feature_id] = tf * idf

        return vector

    def fit_transform(
        self,
        documents: List[Counter]
    ) -> List[Dict[int, float]]:

        self.fit(documents)

        return [
            self.transform(doc)
            for doc in documents
        ]
