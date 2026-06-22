from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
import uvicorn

app = FastAPI(title="IR System API", version="1.0.0")

ir_system = None
query_processor = None
refiner = None


class SearchRequest(BaseModel):
    query: str
    model: str = "bm25"
    top_k: int = 10
    use_refinement: bool = False
    bm25_k1: float = 1.5
    bm25_b: float = 0.75


class EvaluateRequest(BaseModel):
    qrels_path: str
    model: str = "bm25"


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/search")
def search(req: SearchRequest):
    if ir_system is None:
        return {"error": "IR system not initialized"}
    results = ir_system.search(
        query=req.query,
        model=req.model,
        top_k=req.top_k,
        use_refinement=req.use_refinement,
        bm25_k1=req.bm25_k1,
        bm25_b=req.bm25_b,
        query_processor=query_processor,
        refiner=refiner
    )
    return {"query": req.query, "results": results, "count": len(results)}


def init_api(system, qp, ref):
    global ir_system, query_processor, refiner
    ir_system = system
    query_processor = qp
    refiner = ref


def run_api(host: str = "0.0.0.0", port: int = 8000):
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_api()
