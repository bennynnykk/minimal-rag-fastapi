# ================================
# Build embeddings and FAISS index from local documents
# ================================

import pickle     # for saving metadata
from tqdm import tqdm   # progress bar
import numpy as np
import faiss       # vector index library
from sentence_transformers import SentenceTransformer

# import constants and functions from our other files
from config import DATA_DIR, FAISS_INDEX_PATH, METADATA_PATH, CHUNK_SIZE, CHUNK_OVERLAP
from utils import list_documents, load_document, chunk_text


def build_embeddings_and_index():
    """Load documents, chunk them, embed with MiniLM, and save a FAISS index."""
    
    # -------- Load the sentence transformer model --------
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    # -------- Find all documents in data/ --------
    docs = list_documents(DATA_DIR)
    if not docs:
        print("No documents found in", DATA_DIR)
        return

    all_chunks = []   # list of all chunk texts
    metadata = []     # list of info about each chunk

    # -------- Read each document and split into chunks --------
    for doc_id, path in enumerate(docs):
        text = load_document(path)  # read file content
        chunks = chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)

        for chunk_id, chunk_text_val in enumerate(chunks):
            metadata.append({
                "doc_id": doc_id,
                "chunk_id": chunk_id,
                "text": chunk_text_val,
                "filename": path.name
            })
            all_chunks.append(chunk_text_val)

    # -------- Create embeddings for each chunk --------
    print(f"Creating embeddings for {len(all_chunks)} chunks...")
    embeddings = model.encode(all_chunks, show_progress_bar=True, convert_to_numpy=True)

    # -------- Normalize embeddings (for cosine similarity) --------
    faiss.normalize_L2(embeddings)

    # -------- Create FAISS index (Inner Product == Cosine with normalized vectors) --------
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    # -------- Save index and metadata to disk --------
    print("Saving FAISS index to", FAISS_INDEX_PATH)
    faiss.write_index(index, str(FAISS_INDEX_PATH))

    print("Saving metadata to", METADATA_PATH)
    with open(METADATA_PATH, "wb") as f:
        pickle.dump(metadata, f)

    print(f"Done! Indexed {len(all_chunks)} chunks from {len(docs)} documents.")


# -------- Run the function when script is executed --------
if __name__ == "__main__":
    build_embeddings_and_index()
