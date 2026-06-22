# IR System - Information Retrieval Project

An end-to-end Information Retrieval system implementing multiple retrieval models with a Service-Oriented Architecture (SOA), evaluation framework, and interactive UI.

## Features

- **Text Preprocessing**: Cleaning, tokenization, stopword removal, stemming, lemmatization
- **Inverted Index**: Full inverted index with term frequency and document statistics
- **Retrieval Models**:
  - TF-IDF (Vector Space Model) with cosine similarity
  - BM25 (Probabilistic Model) with tunable k1/b parameters
  - Dense Embeddings (Sentence Transformers + FAISS)
  - Hybrid Parallel (score fusion across models)
  - Hybrid Serial (BM25 candidate filtering + Embedding re-ranking)
- **Query Refinement**: Synonym expansion, spelling correction, query history enrichment
- **Evaluation**: MAP, nDCG@10, P@10, Recall@100 with visualization
- **REST API**: FastAPI-based SOA architecture
- **Interactive UI**: Streamlit web interface for search and evaluation

## Project Structure

```
ir_project/
├── data/                    # Raw and processed datasets
├── services/                # SOA microservices
│   ├── preprocessing/      # TextPreprocessor
│   ├── indexing/           # InvertedIndex
│   ├── retrieval/          # TF-IDF, BM25, Embedding, Hybrid retrievers
│   ├── ranking/            # Ranker with multiple strategies
│   ├── evaluation/         # IREvaluator (MAP, nDCG, Precision, Recall)
│   ├── query_refinement/   # QueryProcessor & QueryRefiner
│   └── api_gateway.py      # FastAPI server
├── models/                 # Saved model pickles
├── indexes/                # Saved inverted indexes
├── notebooks/              # Jupyter notebooks (01-05)
│   ├── 01_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_indexing.ipynb
│   ├── 04_models.ipynb
│   └── 05_evaluation.ipynb
├── evaluation/results/     # Metrics JSON + charts
├── ui/app.py               # Streamlit interface
├── main.py                 # CLI entry point
├── setup_project.py        # One-time project setup
└── requirements.txt        # Python dependencies
```

## Quick Start

### 1. Setup

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Run setup (creates directories + downloads NLTK data)
python setup_project.py
```

### 2. Build Models

```bash
# Build with NFCorpus test split (small, includes qrels for evaluation)
python main.py --mode build --dataset beir/nfcorpus/test

# Build with larger dataset
python main.py --mode build --dataset beir/trec-covid
```

### 3. Search

```bash
# Interactive search mode
python main.py --mode search --load
```

### 4. Evaluate

```bash
# Evaluate all models
python main.py --mode evaluate --load
```

### 5. Launch UI

```bash
streamlit run ui/app.py
```

### 6. Launch API

```bash
python main.py --mode serve --load
# API docs at http://localhost:8000/docs
```

## Usage Examples

### Python API

```python
from services.preprocessing.preprocessor import TextPreprocessor
from services.retrieval.retriever import TFIDFRetriever, BM25Retriever, IRSystem

# Load pre-built system
ir_system = IRSystem()
ir_system.models['tfidf'] = TFIDFRetriever.load('models/tfidf_model.pkl')
ir_system.models['bm25'] = BM25Retriever.load('models/bm25_model.pkl')

# Search
results = ir_system.search("machine learning", model="bm25", top_k=10)
for r in results:
    print(f"{r['doc_id']}: {r['score']:.4f} - {r['text'][:100]}")
```

### REST API

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "machine learning", "model": "bm25", "top_k": 5}'
```

## Models Comparison

| Model | Type | Pros | Cons |
|-------|------|------|------|
| TF-IDF | Sparse (VSM) | Fast, interpretable | No semantics |
| BM25 | Sparse (Probabilistic) | State-of-the-art sparse | Parameter tuning |
| Embedding | Dense (Neural) | Semantic matching | Requires GPU for scale |
| Hybrid Parallel | Fusion | Best of both worlds | Slower |
| Hybrid Serial | Cascade | Efficient re-ranking | Two-stage latency |

## Evaluation Metrics

- **MAP** (Mean Average Precision): Average precision across all queries
- **nDCG@10** (Normalized Discounted Cumulative Gain): Ranking quality at top 10
- **P@10** (Precision at 10): Fraction of relevant results in top 10
- **Recall@100**: Coverage of relevant documents in top 100

## Datasets Supported

- `beir/nfcorpus/test` (~3.6K docs) — Medical, good for testing and includes qrels
- `beir/trec-covid` (~171K docs) — Medical research
- `msmarco-passage/dev/small` — General domain QA
- `beir/scifact` (~5K docs) — Scientific claims
- `beir/fiqa` (~57K docs) — Financial domain

## Notebooks

| Notebook | Description |
|----------|-------------|
| `01_exploration.ipynb` | Dataset statistics, document length distribution |
| `02_preprocessing.ipynb` | Text cleaning, tokenization, stemming vs lemmatization |
| `03_indexing.ipynb` | Inverted index construction and analysis |
| `04_models.ipynb` | TF-IDF, BM25, Embedding, Hybrid models |
| `05_evaluation.ipynb` | Full evaluation with metrics and charts |

## Requirements

- Python 3.10+
- See `requirements.txt` for full list
