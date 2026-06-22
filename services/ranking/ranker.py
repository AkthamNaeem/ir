import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class Ranker:
    def __init__(self):
        self.methods = {
            'score_desc': self.rank_by_score_desc,
            'score_asc': self.rank_by_score_asc,
            're_rank': self.re_rank_with_tfidf,
        }

    def rank_by_score_desc(self, query: str, documents: list) -> list:
        return sorted(documents, key=lambda x: x.get('score', 0), reverse=True)

    def rank_by_score_asc(self, query: str, documents: list) -> list:
        return sorted(documents, key=lambda x: x.get('score', 0))

    def re_rank_with_tfidf(self, query: str, documents: list,
                           vectorizer, tfidf_matrix, doc_ids) -> list:
        doc_texts = [d.get('text', '') for d in documents]
        query_vec = vectorizer.transform([query])
        doc_vecs = vectorizer.transform(doc_texts)
        scores = cosine_similarity(query_vec, doc_vecs).flatten()
        for i, doc in enumerate(documents):
            doc['rerank_score'] = float(scores[i])
        return sorted(documents, key=lambda x: x.get('rerank_score', 0), reverse=True)

    def rank(self, query: str, documents: list, method: str = 'score_desc', **kwargs) -> list:
        rank_fn = self.methods.get(method, self.rank_by_score_desc)
        return rank_fn(query, documents, **kwargs)
