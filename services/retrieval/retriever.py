from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle


class TFIDFRetriever:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=2)
        self.doc_matrix = None
        self.doc_ids = []

    def fit(self, documents: list):
        texts = [doc.get('processed_text', doc.get('text', '')) for doc in documents]
        self.doc_ids = [doc['doc_id'] for doc in documents]
        self.doc_matrix = self.vectorizer.fit_transform(texts)

    def retrieve(self, query: str, top_k: int = 100) -> list:
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.doc_matrix).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append({'doc_id': self.doc_ids[idx], 'score': float(scores[idx])})
        return results

    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str):
        with open(path, 'rb') as f:
            return pickle.load(f)


class BM25Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.bm25 = None
        self.doc_ids = []

    def fit(self, documents: list):
        tokenized_corpus = [doc.get('processed_tokens', doc.get('tokens', [])) for doc in documents]
        self.doc_ids = [doc['doc_id'] for doc in documents]
        self.bm25 = BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b)

    def retrieve(self, query_tokens: list, top_k: int = 100) -> list:
        if not query_tokens:
            return []
        scores = self.bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append({'doc_id': self.doc_ids[idx], 'score': float(scores[idx])})
        return results

    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str):
        with open(path, 'rb') as f:
            return pickle.load(f)


class EmbeddingRetriever:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.doc_ids = []
        self.dimension = None

    def fit(self, documents: list, batch_size: int = 64):
        texts = [doc.get('processed_text', doc.get('text', '')) for doc in documents]
        self.doc_ids = [doc['doc_id'] for doc in documents]
        embeddings = self.model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)
        self.dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self.dimension)
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)

    def retrieve(self, query: str, top_k: int = 100) -> list:
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)
        scores, indices = self.index.search(query_embedding, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append({'doc_id': self.doc_ids[idx], 'score': float(score)})
        return results

    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str):
        with open(path, 'rb') as f:
            return pickle.load(f)


class HybridRetrieverParallel:
    def __init__(self, retrievers: dict, weights: dict = None):
        self.retrievers = retrievers
        self.weights = weights or {k: 1.0 / len(retrievers) for k in retrievers}

    def retrieve(self, query: str, query_tokens: list, top_k: int = 100) -> list:
        all_scores = {}
        for name, retriever in self.retrievers.items():
            weight = self.weights.get(name, 1.0)
            if name == 'bm25':
                results = retriever.retrieve(query_tokens, top_k=top_k * 2)
            else:
                results = retriever.retrieve(query, top_k=top_k * 2)
            if results:
                max_score = results[0]['score']
                for r in results:
                    doc_id = r['doc_id']
                    norm_score = (r['score'] / max_score) * weight if max_score > 0 else 0
                    all_scores[doc_id] = all_scores.get(doc_id, 0) + norm_score
        sorted_results = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
        return [{'doc_id': doc_id, 'score': score} for doc_id, score in sorted_results[:top_k]]


class HybridRetrieverSerial:
    def __init__(self, first_stage, second_stage):
        self.first_stage = first_stage
        self.second_stage = second_stage

    def retrieve(self, query: str, query_tokens: list,
                 first_top_k: int = 1000, final_top_k: int = 100,
                 top_k: int = None) -> list:
        if top_k is not None:
            final_top_k = top_k
            first_top_k = max(first_top_k, top_k)
        candidates = self.first_stage.retrieve(query_tokens, top_k=first_top_k)
        candidate_ids = {r['doc_id'] for r in candidates}
        all_results = self.second_stage.retrieve(query, top_k=first_top_k)
        final_results = [r for r in all_results if r['doc_id'] in candidate_ids]
        return final_results[:final_top_k]


class IRSystem:
    def __init__(self, preprocessor=None):
        self.preprocessor = preprocessor
        self.models = {}
        self.documents = []

    def build_models(self, documents: list):
        self.documents = documents
        print("Building TF-IDF...")
        tfidf = TFIDFRetriever()
        tfidf.fit(documents)
        self.models['tfidf'] = tfidf

        print("Building BM25...")
        bm25 = BM25Retriever()
        bm25.fit(documents)
        self.models['bm25'] = bm25

        print("Building Embedding retriever...")
        try:
            emb = EmbeddingRetriever()
            emb.fit(documents)
            self.models['embedding'] = emb

            print("Building Hybrid Parallel...")
            self.models['hybrid_parallel'] = HybridRetrieverParallel({
                'tfidf': tfidf, 'bm25': bm25, 'embedding': emb
            }, weights={'tfidf': 0.3, 'bm25': 0.3, 'embedding': 0.4})

            print("Building Hybrid Serial (BM25 -> Embedding)...")
            self.models['hybrid_serial'] = HybridRetrieverSerial(bm25, emb)
        except Exception as e:
            # Keep sparse retrieval usable when transformer weights cannot be loaded.
            print(f"Embedding retriever unavailable: {e}")
            print("Skipping embedding and hybrid models.")

        print("All models built successfully.")

    def search(self, query: str, model: str = 'bm25',
               top_k: int = 10, use_refinement: bool = False,
               bm25_k1: float = 1.5, bm25_b: float = 0.75,
               query_processor=None, refiner=None) -> list:
        if use_refinement and refiner:
            refined = refiner.refine(query)
            processed = refined['refined_text']
            tokens = refined['refined_tokens']
        elif query_processor:
            proc = query_processor.process_query(query)
            processed = proc['processed_text']
            tokens = proc['tokens']
        elif self.preprocessor:
            tokens = self.preprocessor.preprocess(query)
            processed = ' '.join(tokens)
        else:
            tokens = query.split()
            processed = query

        retriever = self.models.get(model)
        if not retriever:
            return []

        if model == 'bm25':
            if hasattr(retriever, 'k1'):
                retriever.k1 = bm25_k1
                retriever.b = bm25_b
                if getattr(retriever, 'bm25', None) is not None:
                    retriever.bm25.k1 = bm25_k1
                    retriever.bm25.b = bm25_b
            results = retriever.retrieve(tokens, top_k=top_k)
        elif model in ('tfidf', 'embedding'):
            results = retriever.retrieve(processed, top_k=top_k)
        elif 'hybrid' in model:
            results = retriever.retrieve(processed, tokens, top_k=top_k)
        else:
            results = []

        doc_map = {d['doc_id']: d for d in self.documents}
        for r in results:
            if r['doc_id'] in doc_map:
                r['text'] = doc_map[r['doc_id']].get('original_text',
                           doc_map[r['doc_id']].get('text', ''))
            else:
                r['text'] = ''
        return results
