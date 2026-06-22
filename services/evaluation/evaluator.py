import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


class IREvaluator:
    def __init__(self):
        self.metrics = ['MAP', 'nDCG@10', 'P@10', 'Recall@100', 'nDCG']

    def _load_qrels(self, qrels_path: str) -> dict:
        qrels = {}
        with open(qrels_path, 'r', encoding='utf-8') as f:
            first_line = f.readline().strip()
            parts = first_line.split('\t') if '\t' in first_line else first_line.split()
            num_columns = len(parts)

        col_names = ['query_id', 'iteration', 'doc_id', 'relevance'] if num_columns == 4 else ['query_id', 'doc_id', 'relevance']
        df = pd.read_csv(qrels_path, sep='\t', header=None, names=col_names)

        for _, row in df.iterrows():
            qid = str(row['query_id'])
            did = str(row['doc_id'])
            rel = int(row['relevance'])
            if qid not in qrels:
                qrels[qid] = {}
            qrels[qid][did] = rel
        return qrels

    def _compute_map(self, results: list, qrels: dict, k: int = None) -> float:
        if not results:
            return 0.0
        relevant = sum(1 for d in results[:k] if d['doc_id'] in qrels and qrels[d['doc_id']] > 0)
        if relevant == 0:
            return 0.0
        precisions = []
        correct = 0
        for i, doc in enumerate(results[:k]):
            if doc['doc_id'] in qrels and qrels[doc['doc_id']] > 0:
                correct += 1
                precisions.append(correct / (i + 1))
        return float(np.mean(precisions)) if precisions else 0.0

    def _compute_ndcg(self, results: list, qrels: dict, k: int = None) -> float:
        k = k or len(results)
        ideal_rel = sorted([v for v in qrels.values() if v > 0], reverse=True)
        dcg = 0.0
        for i, doc in enumerate(results[:k]):
            rel = qrels.get(doc['doc_id'], 0)
            dcg += (2 ** rel - 1) / np.log2(i + 2)
        idcg = 0.0
        for i in range(min(k, len(ideal_rel))):
            idcg += (2 ** ideal_rel[i] - 1) / np.log2(i + 2)
        return dcg / idcg if idcg > 0 else 0.0

    def _compute_precision(self, results: list, qrels: dict, k: int) -> float:
        if not results:
            return 0.0
        relevant = sum(1 for d in results[:k] if d['doc_id'] in qrels and qrels[d['doc_id']] > 0)
        return relevant / k

    def _compute_recall(self, results: list, qrels: dict, k: int) -> float:
        total_relevant = sum(1 for v in qrels.values() if v > 0)
        if total_relevant == 0:
            return 0.0
        retrieved_relevant = sum(1 for d in results[:k] if d['doc_id'] in qrels and qrels[d['doc_id']] > 0)
        return retrieved_relevant / total_relevant

    def evaluate(self, qrels_path: str, run_results: dict, model_name: str) -> dict:
        all_qrels = self._load_qrels(qrels_path)
        map_scores = []
        ndcg10_scores = []
        p10_scores = []
        recall100_scores = []
        ndcg_scores = []

        for qid, docs in run_results.items():
            qrels = all_qrels.get(qid, {})
            if not docs:
                continue
            map_scores.append(self._compute_map(docs, qrels))
            ndcg10_scores.append(self._compute_ndcg(docs, qrels, k=10))
            p10_scores.append(self._compute_precision(docs, qrels, k=10))
            recall100_scores.append(self._compute_recall(docs, qrels, k=100))
            ndcg_scores.append(self._compute_ndcg(docs, qrels))

        metrics_dict = {
            'model': model_name,
            'MAP': float(np.mean(map_scores)) if map_scores else 0.0,
            'nDCG@10': float(np.mean(ndcg10_scores)) if ndcg10_scores else 0.0,
            'P@10': float(np.mean(p10_scores)) if p10_scores else 0.0,
            'Recall@100': float(np.mean(recall100_scores)) if recall100_scores else 0.0,
            'nDCG': float(np.mean(ndcg_scores)) if ndcg_scores else 0.0,
        }
        print(f"\nResults for {model_name}:")
        for k, v in metrics_dict.items():
            if k != 'model':
                print(f"  {k}: {v:.4f}")
        return metrics_dict

    def compare_models(self, all_results: list, save_path: str = None):
        df = pd.DataFrame(all_results)
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Model Comparison - Information Retrieval', fontsize=16, fontweight='bold')
        metrics = ['MAP', 'nDCG@10', 'P@10', 'Recall@100']
        colors = sns.color_palette("husl", len(df))
        for ax, metric in zip(axes.flatten(), metrics):
            bars = ax.bar(df['model'], df[metric], color=colors)
            ax.set_title(metric)
            ax.set_ylabel('Score')
            ax.set_ylim(0, 1)
            for bar, val in zip(bars, df[metric]):
                ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.01,
                        f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return df
