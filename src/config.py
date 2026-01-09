# ================================
# Configuration file for constants and paths
# ================================

from pathlib import Path  # used to handle file and folder paths easily
from dotenv import load_dotenv
import os

load_dotenv()

# Define base directory (the main project folder)
BASE_DIR = Path(__file__).resolve().parents[1]

# Folder where your documents (PDF/TXT/MD) are stored
DATA_DIR = BASE_DIR / "data"

# Folder where FAISS index and metadata will be saved
INDICES_DIR = BASE_DIR / "indices"
INDICES_DIR.mkdir(parents=True, exist_ok=True)  # create folder if it doesn't exist

# Name of the sentence embedding model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL = os.getenv("GEN_MODEL", "google/flan-t5-large")


# Parameters for text chunking
CHUNK_SIZE = 500       # number of characters per chunk
CHUNK_OVERLAP = 100    # overlap between consecutive chunks (helps keep context)

# Paths where we'll save the index and metadata
FAISS_INDEX_PATH = INDICES_DIR / "index.faiss"
METADATA_PATH = INDICES_DIR / "metadata.pkl"

# Retrieval parameters (for later steps)
TOP_K = 4                   # number of top similar chunks to retrieve
SIMILARITY_THRESHOLD = 0.5  # if similarity < this, we’ll refuse to answer
