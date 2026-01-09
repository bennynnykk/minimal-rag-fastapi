Minimal RAG API (FAISS + Flan-T5 + FastAPI)

A lightweight Retrieval-Augmented Generation (RAG) system that answers questions from local PDF documents using:

FAISS for vector search

Sentence-Transformers all-MiniLM-L6-v2 for embeddings

Flan-T5 (google/flan-t5-base) as the local LLM

MMR reranking for diverse chunk selection

FastAPI + Uvicorn for serving the API

No LangChain dependency — minimal, fast, and easy to extend.

Features

Semantic search over PDF chunks

Cosine similarity via L2-normalized dot product

Similarity threshold for grounded fallback

Combines information across multiple PDFs

Shows citations and retrieved chunks in responses

Interactive test mode available

Example API Request
POST /answer
{
  "question": "What is energy efficiency?",
  "k": 3
}

Example API Response
{
  "question": "What is energy efficiency?",
  "answer": "Energy efficiency means using less energy to produce the same useful output. It is measured by energy consumed per unit of product or service, and helps reduce CO₂ emissions while improving competitiveness.",
  "citations": [
    "[EnergyDoc1.pdf:chunk7]",
    "[EnergyDoc2.pdf:chunk2]"
  ],
  "retrieved": [
    "[EnergyDoc1.pdf:chunk7]",
    "[EnergyDoc2.pdf:chunk2]"
  ],
  "latency_ms": 12034
}

How It Works

PDFs are split into text chunks during the chunking phase

Chunks are embedded using all-MiniLM-L6-v2

Embeddings are stored in a FAISS index with L2 normalization

Query is embedded → normalized → searched in FAISS

Top chunks are reranked using MMR for relevance + diversity

Flan-T5 generates an answer only from retrieved context

If similarity < threshold → model returns grounded fallback:
“I don’t know based on indexed documents.”

Installation
# Clone the repo
git clone <your-repo-url>
cd minimal-rag-fastapi

# Create virtual environment
python -m venv venv
venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

Run Chunking & Indexing
python src/chunk_pdfs.py   # Extract + chunk PDFs
python src/build_index.py  # Build FAISS index from chunks

Start the API Server
uvicorn src.app:app --reload

Notes

The model runs locally, no OpenAI API keys required

k = number of chunks used for final context (more k → more sources considered)

You can increase k to pull knowledge from more PDFs when needed

Works best for short factual answers, summarization, and document grounding

FAISS cosine similarity is calculated as:

cosine similarity
=
𝐴
⋅
𝐵
cosine similarity=A⋅B

after both vectors are L2-normalized