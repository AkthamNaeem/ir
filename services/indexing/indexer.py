import pickle
from collections import defaultdict
from tqdm import tqdm


class InvertedIndex:
    def __init__(self):
        self.index = defaultdict(dict)
        self.doc_lengths = {}
        self.doc_count = 0
        self.avg_doc_length = 0
        self.doc_ids = []

    def build_index(self, documents: list):
        total_length = 0
        for doc in tqdm(documents, desc="Building inverted index"):
            doc_id = doc['doc_id']
            tokens = doc.get('processed_tokens', doc.get('tokens', []))
            self.doc_ids.append(doc_id)
            self.doc_lengths[doc_id] = len(tokens)
            total_length += len(tokens)
            term_freq = defaultdict(int)
            for token in tokens:
                term_freq[token] += 1
            for term, freq in term_freq.items():
                self.index[term][doc_id] = freq
        self.doc_count = len(documents)
        self.avg_doc_length = total_length / self.doc_count if self.doc_count > 0 else 0

    def get_postings(self, term: str) -> dict:
        return self.index.get(term, {})

    def get_document_frequency(self, term: str) -> int:
        return len(self.index.get(term, {}))

    def get_collection_frequency(self, term: str) -> int:
        return sum(self.index.get(term, {}).values())

    def get_vocabulary_size(self) -> int:
        return len(self.index)

    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str):
        with open(path, 'rb') as f:
            return pickle.load(f)
