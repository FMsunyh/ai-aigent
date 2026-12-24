import math
from typing import Dict, List

from drqa.feature import FeatureExtractor
from drqa.tfidf import TfidfVectorizer
from drqa.index import InvertedIndex


class Retriever:
    """
    基于 TF-IDF + Bigram Hashing 的文档检索器。
    """

    def __init__(self, n_features: int = 2 ** 16):

        self.extractor = FeatureExtractor(
            n_features=n_features
        )

        self.vectorizer = TfidfVectorizer()

        self.inverted_index = InvertedIndex()

        self.documents = {}

        self.document_vectors = {}

        self.document_norms = {}

        self.is_indexed = False

    @staticmethod
    def cosine_similarity(
        vector_a: Dict[int, float],
        vector_b: Dict[int, float]
    ) -> float:
        """
        计算两个稀疏向量的余弦相似度。
        """

        if not vector_a or not vector_b:
            return 0.0

        # 只遍历较小的向量
        if len(vector_a) > len(vector_b):
            vector_a, vector_b = vector_b, vector_a

        dot_product = sum(
            value * vector_b.get(feature_id, 0.0)
            for feature_id, value in vector_a.items()
        )

        norm_a = math.sqrt(
            sum(value ** 2 for value in vector_a.values())
        )

        norm_b = math.sqrt(
            sum(value ** 2 for value in vector_b.values())
        )

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot_product / (norm_a * norm_b)

    def index(self, documents: List[dict]):
        """
        构建文档索引。

        documents 示例：
        [
            {"id": 1, "text": "Python is a language"},
            {"id": 2, "text": "FastAPI is a framework"}
        ]
        """

        if not documents:
            raise ValueError("documents cannot be empty")

        self.documents = {}

        self.document_vectors = {}

        self.document_norms = {}

        self.inverted_index = InvertedIndex()

        raw_vectors = []

        document_ids = []

        for document in documents:

            if "id" not in document or "text" not in document:
                raise ValueError("Each document needs id and text")

            document_id = document["id"]

            if document_id in self.documents:
                raise ValueError(
                    f"Duplicate document id: {document_id}"
                )

            text = document["text"]

            if not isinstance(text, str):
                raise TypeError("document text must be a string")

            self.documents[document_id] = document

            raw_vector = self.extractor.transform(text)

            raw_vectors.append(raw_vector)

            document_ids.append(document_id)

        # 计算整个语料库的 IDF
        tfidf_vectors = self.vectorizer.fit_transform(raw_vectors)

        # 构建倒排索引
        for document_id, vector in zip(
            document_ids,
            tfidf_vectors
        ):

            self.document_vectors[document_id] = vector

            norm = math.sqrt(
                sum(value ** 2 for value in vector.values())
            )

            self.document_norms[document_id] = norm

            self.inverted_index.add_document(
                document_id,
                vector
            )

        self.is_indexed = True

        return self

    def search(self, query: str, top_k: int = 5):
        """
        检索相关文档。

        返回：
        [
            {
                "id": 1,
                "text": "...",
                "score": 0.85
            }
        ]
        """

        if not self.is_indexed:
            raise RuntimeError("Please build index first")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        # 1. 查询文本特征提取
        raw_query = self.extractor.transform(query)

        # 2. 转换为 TF-IDF 向量
        query_vector = self.vectorizer.transform(raw_query)

        if not query_vector:
            return []

        # 3. 倒排索引筛选候选文档
        candidates = self.inverted_index.search(query_vector)

        # 4. 计算查询向量范数
        query_norm = math.sqrt(
            sum(value ** 2 for value in query_vector.values())
        )

        if query_norm == 0:
            return []

        # 5. 计算余弦相似度
        results = []

        for document_id in candidates:

            document_vector = self.document_vectors[document_id]

            document_norm = self.document_norms[document_id]

            if document_norm == 0:
                continue

            dot_product = sum(
                value * document_vector.get(feature_id, 0.0)
                for feature_id, value in query_vector.items()
            )

            score = dot_product / (
                query_norm * document_norm
            )

            results.append({
                "id": document_id,
                "text": self.documents[document_id]["text"],
                "score": score
            })

        # 6. 排序，返回 Top-K
        results.sort(
            key=lambda item: (-item["score"], str(item["id"]))
        )

        return results[:top_k]
