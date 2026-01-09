# ================================
# src/rag_pipeline.py
# Retrieval-Augmented Generation with local Hugging Face model + MMR reranking
# ================================

import time
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .config import (
    FAISS_INDEX_PATH,
    METADATA_PATH,
    EMBEDDING_MODEL,
    TOP_K,
    SIMILARITY_THRESHOLD
)

# -------------------- MMR function --------------------
def mmr(query_embedding, doc_embeddings, top_n=10, top_k=4, lambda_mult=0.7):
    """
    Maximal Marginal Relevance (MMR) to ensure diversity in retrieved chunks.
    """
    query_sim = np.dot(doc_embeddings, query_embedding) #how similar is each chunk to the question
    doc_sim = np.dot(doc_embeddings, doc_embeddings.T) #calculated chunk to chunk similarity
    selected = []
    candidates = list(range(len(doc_embeddings)))

    # pick the most relevant doc first
    selected.append(int(np.argmax(query_sim)))
    candidates.remove(selected[0])

    for _ in range(top_k - 1):
        mmr_scores = []
        for candidate in candidates:
            diversity = np.max(doc_sim[candidate, selected]) # Similarity between chunk 1 and chunk 0
            mmr_score = lambda_mult * query_sim[candidate] - (1 - lambda_mult) * diversity
            mmr_scores.append((candidate, mmr_score))
        mmr_scores.sort(key=lambda x: x[1], reverse=True)
        best_candidate = mmr_scores[0][0]
        selected.append(best_candidate)
        candidates.remove(best_candidate)
    return selected


# -------------------- Load model and index --------------------
print("Loading embedding model...")
embedder = SentenceTransformer(EMBEDDING_MODEL)

print("Loading FAISS index...")
index = faiss.read_index(str(FAISS_INDEX_PATH))

print("Loading metadata...")
with open(METADATA_PATH, "rb") as f:
    metadata = pickle.load(f)

print("Loading local language model...")
model_name = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

print("Setup complete.\n")


# -------------------- RAG pipeline function --------------------
def rag_answer(question: str, top_k: int = TOP_K):
    """
    Main RAG pipeline: embed query -> retrieve -> rerank -> generate answer
    """
    start_time = time.time()

    # ---- 1. Embed the question ----
    query_vec = embedder.encode([question], convert_to_numpy=True)
    faiss.normalize_L2(query_vec)

    # ---- 2. Search in FAISS ----
    N = 10  # get top 10 before reranking
    scores, indices = index.search(query_vec, N)

    # ---- 3. Handle low-confidence cases ----
    top_score = float(scores[0][0])
    
    if top_score < SIMILARITY_THRESHOLD:
        return {
            "answer": "I don't know based on the indexed documents.",
            "sources": [],
            "latency_sec": round(time.time() - start_time, 2),
            "tokens": 0
        }

    # ---- 4. Prepare candidates for MMR ----
    candidate_texts = [metadata[i]["text"] for i in indices[0]]
    candidate_embeddings = embedder.encode(candidate_texts, convert_to_numpy=True)
    faiss.normalize_L2(candidate_embeddings)

    # ---- 5. Apply MMR ----
    selected_idx = mmr(
        query_vec[0],
        candidate_embeddings,
        top_n=N,
        top_k=top_k,
        lambda_mult=0.7
    )
    final_indices = [indices[0][i] for i in selected_idx]

    # ---- 6. Build context & citations ----
    context = "\n\n".join(metadata[i]["text"] for i in final_indices)
    sources = [f"[{metadata[i]['filename']}:{metadata[i]['chunk_id']}]" for i in final_indices]

    # ---- 7. Build grounded prompt ----
    prompt = f"""
Use only the information provided in the CONTEXT section to answer the QUESTION clearly and in complete sentences.
If the answer is not in the context, reply exactly with: "I don't know based on the indexed documents."

Context:
{context}

Question: {question}

Provide a detailed answer:"""

    # ---- 8. Generate with Flan-T5 ----
    inputs = tokenizer(prompt, return_tensors="pt", max_length=1024, truncation=True)
    outputs = model.generate(
        inputs.input_ids,
        max_length=2048,
        min_length=100,
        #max_new_tokens=3000,
        num_beams=4,
        early_stopping=True,
        no_repeat_ngram_size=3,
        #length_penalty=1.2 
        
    )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    elapsed = round(time.time() - start_time, 2)
    tokens = len(prompt.split())  # rough token estimate

    # ---- 9. Return structured result ----
    return {
        "answer": response.strip(),
        "sources": sources,
        "latency_sec": elapsed,
        "tokens": tokens
    }


# -------------------- Run a test question --------------------
if __name__ == "__main__":
    while True:
        q = input("\nAsk a question (or type 'exit'): ")
        if q.lower() == "exit":
            break
        result = rag_answer(q)
        print("\n Answer:", result["answer"])
        print("Sources:", " ".join(result["sources"]))
        print("Latency:", result["latency_sec"], "seconds")