from sentence_transformers import SentenceTransformer
from vector_store import load_index

_model = None
_index = None
_documents = None

def _init():
    global _model, _index, _documents
    if _model is None:
        # RAG UPGRADE 1: Better embedding model for legal text
        # Was: all-MiniLM-L6-v2 (generic)
        # Now: BAAI/bge-base-en-v1.5 (better for legal queries)
        # NOTE: After changing this, re-run: python index_laws.py
        _model = SentenceTransformer("BAAI/bge-base-en-v1.5")
        _index, _documents = load_index()

def retrieve(query, k=5):
    _init()
    embedding = _model.encode([query])
    distances, indices = _index.search(embedding, k)

    results = []
    for d, i in zip(distances[0], indices[0]):
        score = float(1 / (1 + d))
        results.append((_documents[i], score))

    return results

def retrieve_text(query, k=5):
    """Returns combined plain text for LLM consumption (original function kept for compatibility)"""
    results = retrieve(query, k)
    texts = []
    for doc, score in results:
        if hasattr(doc, "page_content"):
            texts.append(doc.page_content)
        else:
            texts.append(str(doc))
    return "\n\n".join(texts)

# BUG 5 FIX + RAG UPGRADE 2: New function that also returns source citations
def retrieve_text_with_sources(query, k=5):
    """Returns (combined_text, list_of_sources) so the UI can show attribution."""
    results = retrieve(query, k)
    texts, sources = [], []

    for doc, score in results:
        if hasattr(doc, "page_content"):
            texts.append(doc.page_content)
            # Clean up file path to a readable name
            src = doc.metadata.get("source", "Legal Document")
            src = src.split("/")[-1].replace(".pdf", "").replace("_", " ").replace("-", " ").title()
            sources.append(src)
        else:
            texts.append(str(doc))
            sources.append("Legal Document")

    return "\n\n".join(texts), list(set(sources))
