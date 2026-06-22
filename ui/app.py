import streamlit as st
import sys
import os
import json
import pickle

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)


def project_path(*parts):
    return os.path.join(PROJECT_ROOT, *parts)

from services.preprocessing.preprocessor import TextPreprocessor
from services.query_refinement.refiner import QueryProcessor, QueryRefiner

st.set_page_config(page_title="IR System - Information Retrieval", page_icon="🔍", layout="wide")

st.title("🔍 Information Retrieval System")
st.markdown("---")

@st.cache_resource
def load_system():
    from services.retrieval.retriever import TFIDFRetriever, BM25Retriever, EmbeddingRetriever, IRSystem, HybridRetrieverParallel, HybridRetrieverSerial
    try:
        tfidf_path = project_path('models', 'tfidf_model.pkl')
        bm25_path = project_path('models', 'bm25_model.pkl')
        documents_path = project_path('data', 'processed', 'documents.pkl')

        tfidf = TFIDFRetriever.load(tfidf_path)
        bm25 = BM25Retriever.load(bm25_path)
        with open(documents_path, 'rb') as f:
            documents = pickle.load(f)
        preprocessor = TextPreprocessor()
        ir = IRSystem(preprocessor)
        ir.documents = documents
        ir.models['tfidf'] = tfidf
        ir.models['bm25'] = bm25
        try:
            emb = EmbeddingRetriever.load(project_path('models', 'embedding_model.pkl'))
            ir.models['embedding'] = emb
            ir.models['hybrid_parallel'] = HybridRetrieverParallel(
                {'tfidf': tfidf, 'bm25': bm25, 'embedding': emb},
                weights={'tfidf': 0.3, 'bm25': 0.3, 'embedding': 0.4}
            )
            ir.models['hybrid_serial'] = HybridRetrieverSerial(bm25, emb)
        except FileNotFoundError:
            st.warning("Embedding model not found. Some models unavailable.")
        return ir, preprocessor, documents
    except FileNotFoundError as e:
        missing_file = os.path.relpath(e.filename, PROJECT_ROOT) if getattr(e, 'filename', None) else str(e)
        st.error(f"Could not load models: missing `{missing_file}`")
        st.info("Run `python main.py --mode build` from the `ir_project` directory first to build the models.")
        return None, None, None
    except Exception as e:
        st.error(f"Could not load models: {e}")
        st.info("Run `python main.py --mode build` from the `ir_project` directory first to build the models.")
        return None, None, None


AVAILABLE_MODELS = {
    "bm25": "BM25",
    "tfidf": "TF-IDF",
    "embedding": "Embedding",
    "hybrid_parallel": "Hybrid Parallel",
    "hybrid_serial": "Hybrid Serial",
}


ir_system, preprocessor, documents = load_system()
enabled_models = [model for model in AVAILABLE_MODELS if ir_system and model in ir_system.models]

if not enabled_models:
    enabled_models = ["bm25", "tfidf"]

with st.sidebar:
    st.header("⚙️ Settings")
    dataset_choice = st.selectbox("Dataset", ["beir/nfcorpus", "msmarco-passage/dev/small", "beir/trec-covid"])
    model = st.selectbox(
        "Retrieval Model",
        enabled_models,
        format_func=lambda model_name: AVAILABLE_MODELS.get(model_name, model_name),
    )
    use_refinement = st.toggle("Query Refinement (synonyms + history)", value=False)
    top_k = st.slider("Number of results", 1, 50, 10)
    if model == "bm25":
        st.subheader("BM25 Parameters")
        bm25_k1 = st.slider("k1 (term saturation)", 0.5, 3.0, 1.5, 0.1)
        bm25_b = st.slider("b (length normalization)", 0.0, 1.0, 0.75, 0.05)
    else:
        bm25_k1, bm25_b = 1.5, 0.75
    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    **IR System** implementing:
    - TF-IDF (Vector Space Model)
    - BM25 (Probabilistic Model)
        - Dense Embeddings (Sentence Transformers)
    - Hybrid Parallel & Serial
    """)

if ir_system and "embedding" not in ir_system.models:
    st.info("Embedding-based models are unavailable in this environment, so the app is using BM25 and TF-IDF only.")

col1, col2 = st.columns([3, 1])
with col1:
    query = st.text_input("Enter your search query:", placeholder="Search...")
with col2:
    search_btn = st.button("🔍 Search", use_container_width=True, type="primary")

if search_btn and query and ir_system:
    with st.spinner("Searching..."):
        qp = QueryProcessor(preprocessor) if preprocessor else None
        refiner = QueryRefiner(preprocessor) if preprocessor else None
        results = ir_system.search(
            query, model=model, top_k=top_k,
            use_refinement=use_refinement,
            bm25_k1=bm25_k1, bm25_b=bm25_b,
            query_processor=qp, refiner=refiner
        )

    st.subheader(f"📋 Results ({len(results)} found)")
    if results:
        for i, result in enumerate(results, 1):
            score = result.get('score', 0)
            doc_id = result.get('doc_id', 'N/A')
            text = result.get('text', 'No content available')
            st.markdown(f"**#{i} — {doc_id}** (Score: `{score:.4f}`)")
            if len(text) > 300:
                short_text = text[:300] + "..."
                st.markdown(f"> {short_text}")
            else:
                st.markdown(f"> {text}")
            st.markdown("---")
    else:
        st.info("No results found. Try a different query or model.")

elif not ir_system:
    st.warning("⚠️ Models not loaded. Run `python main.py --mode build` first to initialize the system.")

st.markdown("---")
st.markdown("### 📊 Evaluation Results")
if st.button("Load Evaluation Results"):
    try:
        with open(project_path('evaluation', 'results', 'all_metrics.json')) as f:
            metrics = json.load(f)
        st.dataframe(metrics, use_container_width=True)
        chart_path = project_path('evaluation', 'results', 'charts', 'comparison.png')
        if os.path.exists(chart_path):
            st.image(chart_path, caption="Model Comparison")
    except:
        st.warning("No evaluation results found. Run `python main.py --mode evaluate` first.")
