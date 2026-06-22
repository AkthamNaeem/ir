import os
import sys
import argparse
import json
import ir_datasets
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def project_path(*parts):
    return os.path.join(PROJECT_ROOT, *parts)

from services.preprocessing.preprocessor import TextPreprocessor
from services.indexing.indexer import InvertedIndex
from services.retrieval.retriever import IRSystem
from services.query_refinement.refiner import QueryProcessor, QueryRefiner
from services.evaluation.evaluator import IREvaluator


def load_dataset(dataset_name: str, max_docs: int = None):
    print(f"Loading dataset: {dataset_name}")
    try:
        dataset = ir_datasets.load(dataset_name)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Falling back to sample data...")
        return generate_sample_data()

    documents = []
    for i, doc in enumerate(tqdm(dataset.docs_iter(), desc="Loading docs")):
        if max_docs and i >= max_docs:
            break
        documents.append({
            'doc_id': doc.doc_id,
            'text': doc.text,
            'original_text': doc.text,
        })
    queries = []
    for query in dataset.queries_iter():
        queries.append({'query_id': query.query_id, 'text': query.text})
    qrels = []
    if hasattr(dataset, 'qrels_iter'):
        try:
            for qrel in dataset.qrels_iter():
                qrels.append({'query_id': qrel.query_id, 'doc_id': qrel.doc_id, 'relevance': qrel.relevance})
        except Exception as e:
            print(f"Could not load qrels: {e}")
    return documents, queries, qrels


def generate_sample_data():
    documents = [
        {'doc_id': 'D1', 'text': 'The quick brown fox jumps over the lazy dog', 'original_text': 'The quick brown fox jumps over the lazy dog'},
        {'doc_id': 'D2', 'text': 'Machine learning is a subset of artificial intelligence', 'original_text': 'Machine learning is a subset of artificial intelligence'},
        {'doc_id': 'D3', 'text': 'Deep learning uses neural networks with many layers', 'original_text': 'Deep learning uses neural networks with many layers'},
        {'doc_id': 'D4', 'text': 'Natural language processing enables computers to understand text', 'original_text': 'Natural language processing enables computers to understand text'},
        {'doc_id': 'D5', 'text': 'Information retrieval is finding relevant documents for a query', 'original_text': 'Information retrieval is finding relevant documents for a query'},
        {'doc_id': 'D6', 'text': 'Python is a popular programming language for data science', 'original_text': 'Python is a popular programming language for data science'},
        {'doc_id': 'D7', 'text': 'Search engines use inverted indexes for fast lookup', 'original_text': 'Search engines use inverted indexes for fast lookup'},
        {'doc_id': 'D8', 'text': 'TF-IDF stands for term frequency inverse document frequency', 'original_text': 'TF-IDF stands for term frequency inverse document frequency'},
        {'doc_id': 'D9', 'text': 'BM25 is a probabilistic ranking function used in information retrieval', 'original_text': 'BM25 is a probabilistic ranking function used in information retrieval'},
        {'doc_id': 'D10', 'text': 'Word embeddings represent words as dense vectors', 'original_text': 'Word embeddings represent words as dense vectors'},
    ]
    queries = [
        {'query_id': 'Q1', 'text': 'machine learning'},
        {'query_id': 'Q2', 'text': 'information retrieval'},
        {'query_id': 'Q3', 'text': 'search engines'},
    ]
    qrels = [
        {'query_id': 'Q1', 'doc_id': 'D2', 'relevance': 3},
        {'query_id': 'Q1', 'doc_id': 'D3', 'relevance': 2},
        {'query_id': 'Q2', 'doc_id': 'D5', 'relevance': 3},
        {'query_id': 'Q2', 'doc_id': 'D8', 'relevance': 2},
        {'query_id': 'Q2', 'doc_id': 'D9', 'relevance': 2},
        {'query_id': 'Q3', 'doc_id': 'D7', 'relevance': 3},
        {'query_id': 'Q3', 'doc_id': 'D1', 'relevance': 1},
    ]
    return documents, queries, qrels


def build(dataset_name: str = 'beir/nfcorpus', max_docs: int = 1000):
    print("=" * 60)
    print("IR System - Build Mode")
    print("=" * 60)

    documents, queries, qrels = load_dataset(dataset_name, max_docs)
    print(f"Loaded {len(documents)} documents, {len(queries)} queries, {len(qrels)} qrels")

    os.makedirs(project_path('data', 'processed'), exist_ok=True)
    os.makedirs(project_path('data', 'raw', 'dataset1'), exist_ok=True)

    with open(project_path('data', 'raw', 'dataset1', 'corpus.jsonl'), 'w', encoding='utf-8') as f:
        for doc in documents:
            f.write(json.dumps(doc, ensure_ascii=False) + '\n')
    with open(project_path('data', 'raw', 'dataset1', 'queries.jsonl'), 'w', encoding='utf-8') as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + '\n')
    if qrels:
        with open(project_path('data', 'raw', 'dataset1', 'qrels.tsv'), 'w', encoding='utf-8') as f:
            for q in qrels:
                f.write(f"{q['query_id']}\t0\t{q['doc_id']}\t{q['relevance']}\n")

    preprocessor = TextPreprocessor()
    print("\nPreprocessing documents...")
    for doc in tqdm(documents):
        doc['processed_tokens'] = preprocessor.preprocess(doc['text'])
        doc['processed_text'] = ' '.join(doc['processed_tokens'])

    print("\nBuilding inverted index...")
    index = InvertedIndex()
    index.build_index(documents)
    os.makedirs(project_path('indexes'), exist_ok=True)
    index.save(project_path('indexes', 'inverted_index.pkl'))
    print(f"Vocabulary size: {index.get_vocabulary_size()}")

    print("\nBuilding retrieval models...")
    ir_system = IRSystem(preprocessor)
    ir_system.build_models(documents)
    os.makedirs(project_path('models'), exist_ok=True)
    ir_system.models['tfidf'].save(project_path('models', 'tfidf_model.pkl'))
    ir_system.models['bm25'].save(project_path('models', 'bm25_model.pkl'))
    if 'embedding' in ir_system.models:
        ir_system.models['embedding'].save(project_path('models', 'embedding_model.pkl'))

    with open(project_path('data', 'processed', 'documents.pkl'), 'wb') as f:
        import pickle
        pickle.dump(documents, f)
    with open(project_path('data', 'processed', 'queries.json'), 'w', encoding='utf-8') as f:
        json.dump(queries, f, ensure_ascii=False, indent=2)
    with open(project_path('data', 'processed', 'qrels.json'), 'w', encoding='utf-8') as f:
        json.dump(qrels, f, ensure_ascii=False, indent=2)

    print("\nAll models built and saved successfully!")
    return ir_system, preprocessor, documents, queries, qrels


def search_mode(ir_system, preprocessor, documents):
    qp = QueryProcessor(preprocessor)
    refiner = QueryRefiner(preprocessor)

    print("\n" + "=" * 60)
    print("Search Mode - Type your queries (or 'quit' to exit)")
    print("=" * 60)

    while True:
        query = input("\nQuery: ").strip()
        if query.lower() in ('quit', 'exit', 'q'):
            break
        if not query:
            continue

        print("\nAvailable models: tfidf, bm25, embedding, hybrid_parallel, hybrid_serial")
        model = input("Model (default: bm25): ").strip() or 'bm25'
        use_ref = input("Use query refinement? (y/n, default: n): ").strip().lower() == 'y'
        top_k = int(input("Number of results (default: 10): ").strip() or '10')

        results = ir_system.search(query, model=model, top_k=top_k,
                                   use_refinement=use_ref,
                                   query_processor=qp, refiner=refiner)

        print(f"\nResults ({len(results)} found):")
        for i, r in enumerate(results, 1):
            score = r.get('score', 0)
            text = r.get('text', '')[:150]
            print(f"  {i}. [{r['doc_id']}] (score: {score:.4f}) {text}...")


def evaluate_mode(ir_system, documents, queries, qrels):
    print("\n" + "=" * 60)
    print("Evaluation Mode")
    print("=" * 60)

    qp = QueryProcessor(ir_system.preprocessor or TextPreprocessor())
    refiner = QueryRefiner(ir_system.preprocessor or TextPreprocessor())

    tmp_qrels_path = project_path('data', 'raw', 'dataset1', 'qrels.tsv')
    if not os.path.exists(tmp_qrels_path) and qrels:
        with open(tmp_qrels_path, 'w', encoding='utf-8') as f:
            for q in qrels:
                f.write(f"{q['query_id']}\t0\t{q['doc_id']}\t{q['relevance']}\n")
    if not os.path.exists(tmp_qrels_path):
        print("No qrels.tsv found. Use a dataset split with relevance judgments, e.g. beir/nfcorpus/test.")
        return
    if not queries:
        print("No queries found. Rebuild the project before evaluation.")
        return

    evaluator = IREvaluator()
    all_metrics = []

    for model_name in ['tfidf', 'bm25', 'embedding', 'hybrid_parallel', 'hybrid_serial']:
        if model_name not in ir_system.models:
            print(f"Skipping {model_name} - not available")
            continue

        print(f"\nEvaluating {model_name}...")
        run_results = {}
        for query in tqdm(queries, desc=f"Processing queries for {model_name}"):
            results = ir_system.search(query['text'], model=model_name, top_k=100,
                                       query_processor=qp, refiner=refiner)
            run_results[query['query_id']] = results

        metrics = evaluator.evaluate(tmp_qrels_path, run_results, model_name)
        all_metrics.append(metrics)

    if all_metrics:
        os.makedirs(project_path('evaluation', 'results'), exist_ok=True)
        with open(project_path('evaluation', 'results', 'all_metrics.json'), 'w', encoding='utf-8') as f:
            json.dump(all_metrics, f, indent=2)
        evaluator.compare_models(all_metrics, save_path=project_path('evaluation', 'results', 'charts', 'comparison.png'))
        print("\nResults saved to evaluation/results/")
        print("Chart saved to evaluation/results/charts/comparison.png")


def serve_mode(ir_system, preprocessor):
    from services.query_refinement.refiner import QueryProcessor, QueryRefiner
    from services.api_gateway import init_api, run_api
    qp = QueryProcessor(preprocessor)
    refiner = QueryRefiner(preprocessor)
    init_api(ir_system, qp, refiner)
    print("\nStarting API server on http://0.0.0.0:8000")
    print("API docs: http://localhost:8000/docs")
    run_api()


def load_jsonl(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def load_qrels(path: str) -> list:
    if not os.path.exists(path):
        return []
    qrels = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 4:
                qid, _, did, rel = parts
            elif len(parts) == 3:
                qid, did, rel = parts
            else:
                continue
            qrels.append({'query_id': qid, 'doc_id': did, 'relevance': int(rel)})
    return qrels


def main():
    parser = argparse.ArgumentParser(description='IR System - Information Retrieval Project')
    parser.add_argument('--mode', choices=['build', 'search', 'evaluate', 'serve', 'all'],
                        default='build', help='Operation mode')
    parser.add_argument('--dataset', type=str, default='beir/nfcorpus/test',
                        help='Dataset name from ir-datasets (e.g., beir/nfcorpus, msmarco-passage/dev/small)')
    parser.add_argument('--max-docs', type=int, default=None,
                        help='Maximum number of documents to load')
    parser.add_argument('--load', action='store_true',
                        help='Load previously saved models instead of rebuilding')

    args = parser.parse_args()

    if args.load:
        print("Loading saved models...")
        import pickle
        from services.retrieval.retriever import (
            TFIDFRetriever, BM25Retriever, EmbeddingRetriever,
            HybridRetrieverParallel, HybridRetrieverSerial
        )

        preprocessor = TextPreprocessor()
        ir_system = IRSystem(preprocessor)
        ir_system.models['tfidf'] = TFIDFRetriever.load(project_path('models', 'tfidf_model.pkl'))
        ir_system.models['bm25'] = BM25Retriever.load(project_path('models', 'bm25_model.pkl'))
        embedding_path = project_path('models', 'embedding_model.pkl')
        if os.path.exists(embedding_path):
            try:
                ir_system.models['embedding'] = EmbeddingRetriever.load(embedding_path)
                ir_system.models['hybrid_parallel'] = HybridRetrieverParallel(
                    {
                        'tfidf': ir_system.models['tfidf'],
                        'bm25': ir_system.models['bm25'],
                        'embedding': ir_system.models['embedding'],
                    },
                    weights={'tfidf': 0.3, 'bm25': 0.3, 'embedding': 0.4}
                )
                ir_system.models['hybrid_serial'] = HybridRetrieverSerial(
                    ir_system.models['bm25'], ir_system.models['embedding']
                )
            except Exception as e:
                print(f"Embedding model could not be loaded: {e}")
        with open(project_path('data', 'processed', 'documents.pkl'), 'rb') as f:
            documents = pickle.load(f)
        ir_system.documents = documents
        queries = load_jsonl(project_path('data', 'raw', 'dataset1', 'queries.jsonl'))
        qrels = load_qrels(project_path('data', 'raw', 'dataset1', 'qrels.tsv'))
        print("Models loaded successfully!")
    else:
        if args.mode in ('build', 'all'):
            ir_system, preprocessor, documents, queries, qrels = build(args.dataset, args.max_docs)
        else:
            ir_system, preprocessor, documents, queries, qrels = build(args.dataset, args.max_docs)

    if args.mode == 'search':
        search_mode(ir_system, preprocessor, documents)
    elif args.mode == 'evaluate':
        evaluate_mode(ir_system, documents, queries, qrels)
    elif args.mode == 'serve':
        serve_mode(ir_system, preprocessor)
    elif args.mode == 'all':
        evaluate_mode(ir_system, documents, queries, qrels)
        serve_mode(ir_system, preprocessor)


if __name__ == "__main__":
    main()
