from nltk.corpus import wordnet
from services.preprocessing.preprocessor import TextPreprocessor


class QueryProcessor:
    def __init__(self, preprocessor: TextPreprocessor):
        self.preprocessor = preprocessor

    def process_query(self, query: str) -> dict:
        tokens = self.preprocessor.preprocess(query)
        processed_text = ' '.join(tokens)
        return {
            'original': query,
            'tokens': tokens,
            'processed_text': processed_text
        }


class QueryRefiner:
    def __init__(self, preprocessor):
        self.preprocessor = preprocessor
        self.query_history = []

    def add_synonyms(self, tokens: list) -> list:
        expanded = list(tokens)
        for token in tokens:
            synsets = wordnet.synsets(token)
            for syn in synsets[:2]:
                for lemma in syn.lemmas()[:1]:
                    synonym = lemma.name().replace('_', ' ')
                    if synonym != token and synonym not in expanded:
                        expanded.append(synonym)
        return expanded

    def correct_spelling(self, query: str) -> str:
        try:
            from spellchecker import SpellChecker
            spell = SpellChecker()
            words = query.split()
            corrected = [spell.correction(w) or w for w in words]
            return ' '.join(corrected)
        except ImportError:
            return query

    def enrich_from_history(self, query: str, top_n: int = 3) -> str:
        if not self.query_history:
            return query
        recent = self.query_history[-top_n:]
        enriched = query + ' ' + ' '.join(recent)
        return enriched

    def refine(self, query: str, use_synonyms: bool = True,
               use_history: bool = True) -> dict:
        refined = query
        if use_history:
            refined = self.enrich_from_history(refined)
        tokens = self.preprocessor.preprocess(refined)
        if use_synonyms:
            tokens = self.add_synonyms(tokens)
        self.query_history.append(query)
        return {
            'original': query,
            'refined_tokens': tokens,
            'refined_text': ' '.join(tokens)
        }
