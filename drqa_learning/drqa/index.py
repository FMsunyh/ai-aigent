from collections import defaultdict
from typing import Dict, Set


class InvertedIndex:
    """
    倒排索引：

    feature_id -> document_ids
    """

    def __init__(self):

        self.index: Dict[int, Set[int]] = defaultdict(set)

    def add_document(
        self,
        document_id: int,
        vector: Dict[int, float]
    ):

        for feature_id in vector.keys():

            self.index[feature_id].add(document_id)

    def search(self, query_vector: Dict[int, float]) -> Set[int]:
        """
        根据查询向量获取候选文档。
        """

        candidates = set()

        for feature_id in query_vector.keys():

            document_ids = self.index.get(
                feature_id,
                set()
            )

            candidates.update(document_ids)

        return candidates

    def get_postings(self, feature_id: int):

        return self.index.get(feature_id, set())
