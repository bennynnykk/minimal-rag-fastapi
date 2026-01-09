# ==========================================
# src/app.py
# FastAPI RAG service  —  matches assignment spec
# ==========================================

import time, json, logging
from datetime import datetime
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
import os

# load .env
load_dotenv()

# --- Import main RAG pipeline
from .rag_pipeline import rag_answer

# --- Config values
TOP_K = int(os.getenv("TOP_K", 6))

# --- Setup logging
logging.basicConfig(
    filename="rag_requests.log",
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
)

# --- FastAPI app
app = FastAPI(title="Minimal RAG Service")
from typing import Optional
class Question(BaseModel):
    question: str
    #k: int | None = TOP_K   # optional override of k per request
    
    k: Optional[int] = TOP_K  # optional override of k per request


@app.post("/answer")
def answer(question: Question):
    """
    Endpoint: POST /answer
    Body: { "question": "string", "k": int }
    Response: { "answer", "citations", "retrieved", "latency_ms" }
    """
    start = time.time()
    result = rag_answer(question.question, top_k=question.k)
    latency_ms = round((time.time() - start) * 1000, 1)

    # log observability info
    logging.info(
        json.dumps({
            "timestamp": datetime.utcnow().isoformat(),
            "question": question.question,
            "k": question.k,
            "retrieved": result.get("sources", []),
            "latency_ms": latency_ms,
            "tokens": result.get("tokens", None)
        })
    )

    return {
        "question": question.question,
        "answer": result["answer"],
        "citations": result["sources"],
        "retrieved": result["sources"],
        "latency_ms": latency_ms
    }


@app.get("/")
def root():
    return {"message": "RAG API running. Use POST /answer {question,k}."}
