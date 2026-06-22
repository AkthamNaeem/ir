import argparse
import ir_datasets
import json
import os


def download_dataset(dataset_name: str, output_dir: str = "data/raw", max_docs: int = None):
    print(f"Loading dataset: {dataset_name}")
    try:
        dataset = ir_datasets.load(dataset_name)
    except Exception as e:
        print(f"Error: {e}")
        return

    out = os.path.join(output_dir, dataset_name.replace("/", "_"))
    os.makedirs(out, exist_ok=True)

    docs = []
    for i, doc in enumerate(dataset.docs_iter()):
        if max_docs and i >= max_docs:
            break
        docs.append({"doc_id": doc.doc_id, "text": doc.text, "title": getattr(doc, "title", "")})

    with open(os.path.join(out, "corpus.jsonl"), "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"Saved {len(docs)} documents to {out}/corpus.jsonl")

    queries = [{"query_id": q.query_id, "text": q.text} for q in dataset.queries_iter()]
    with open(os.path.join(out, "queries.jsonl"), "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"Saved {len(queries)} queries to {out}/queries.jsonl")

    qrels = [(q.query_id, q.doc_id, q.relevance) for q in dataset.qrels_iter()]
    if qrels:
        with open(os.path.join(out, "qrels.tsv"), "w", encoding="utf-8") as f:
            for qid, did, rel in qrels:
                f.write(f"{qid}\t0\t{did}\t{rel}\n")
        print(f"Saved {len(qrels)} qrels to {out}/qrels.tsv")

    print(f"Dataset {dataset_name} downloaded successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download IR dataset")
    parser.add_argument("--dataset", type=str, default="beir/nfcorpus", help="Dataset name from ir-datasets")
    parser.add_argument("--output", type=str, default="data/raw", help="Output directory")
    parser.add_argument("--max-docs", type=int, default=None, help="Max documents to download")
    args = parser.parse_args()
    download_dataset(args.dataset, args.output, args.max_docs)
