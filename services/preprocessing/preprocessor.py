import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize


class TextPreprocessor:
    def __init__(self, use_stemming=False, use_lemmatization=True,
                 remove_stopwords=True, language='english'):
        self.use_stemming = use_stemming
        self.use_lemmatization = use_lemmatization
        self.remove_stopwords = remove_stopwords
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words(language))

    def clean_text(self, text: str) -> str:
        if not text:
            return ""
        text = text.lower()
        text = re.sub(r'http\S+|www\S+', '', text)
        text = text.translate(str.maketrans('', '', string.punctuation))
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def tokenize(self, text: str) -> list:
        return word_tokenize(text)

    def remove_stop_words(self, tokens: list) -> list:
        return [t for t in tokens if t not in self.stop_words]

    def stem(self, tokens: list) -> list:
        return [self.stemmer.stem(t) for t in tokens]

    def lemmatize(self, tokens: list) -> list:
        return [self.lemmatizer.lemmatize(t) for t in tokens]

    def preprocess(self, text: str) -> list:
        text = self.clean_text(text)
        tokens = self.tokenize(text)
        if self.remove_stopwords:
            tokens = self.remove_stop_words(tokens)
        if self.use_stemming:
            tokens = self.stem(tokens)
        elif self.use_lemmatization:
            tokens = self.lemmatize(tokens)
        return tokens

    def preprocess_to_string(self, text: str) -> str:
        return ' '.join(self.preprocess(text))
