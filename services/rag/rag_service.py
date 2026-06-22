import json
import requests


class RAGService:
    def __init__(self, llm_endpoint: str = None, model: str = "ollama"):
        self.llm_endpoint = llm_endpoint or "http://localhost:11434/api/generate"
        self.model = model

    def _query_ollama(self, prompt: str, model: str = "llama3") -> str:
        try:
            resp = requests.post(
                self.llm_endpoint,
                json={"model": model, "prompt": prompt, "stream": False},
                timeout=30
            )
            return resp.json().get("response", "")
        except Exception as e:
            return f"[RAG Error: {e}]"

    def _query_openai(self, prompt: str, api_key: str = None, model: str = "gpt-3.5-turbo") -> str:
        try:
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json={"model": model, "messages": [{"role": "user", "content": prompt}]},
                timeout=30
            )
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            return f"[RAG Error: {e}]"

    def generate(self, query: str, retrieved_docs: list, top_k: int = 3,
                 api_key: str = None, llm_model: str = "llama3") -> str:
        context_parts = []
        for doc in retrieved_docs[:top_k]:
            text = doc.get('text', doc.get('content', ''))
            context_parts.append(f"- {text[:500]}")
        context = "\n".join(context_parts)

        prompt = f"""You are a helpful assistant. Answer the question based ONLY on the provided context.

Context:
{context}

Question: {query}

Answer:"""

        if self.model == "openai":
            return self._query_openai(prompt, api_key=api_key, model=llm_model)
        return self._query_ollama(prompt, model=llm_model)

    def generate_with_sources(self, query: str, retrieved_docs: list, top_k: int = 3,
                              api_key: str = None, llm_model: str = "llama3") -> dict:
        answer = self.generate(query, retrieved_docs, top_k, api_key, llm_model)
        sources = [
            {"doc_id": d["doc_id"], "score": d.get("score", 0)}
            for d in retrieved_docs[:top_k]
        ]
        return {"query": query, "answer": answer, "sources": sources, "source_count": len(sources)}
