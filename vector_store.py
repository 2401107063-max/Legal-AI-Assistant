import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

_model = None

def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("BAAI/bge-base-en-v1.5")
    return _model

def build_index(documents):
    model = _get_model()

    texts = []
    for doc in documents:
        if hasattr(doc, "page_content"):
            texts.append(doc.page_content)
        else:
            texts.append(str(doc))

    print(f"Encoding {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    faiss.write_index(index, "faiss.index")
    with open("documents.pkl", "wb") as f:
        pickle.dump(documents, f)

    print(f"Index built: {index.ntotal} vectors saved to faiss.index")

def load_index():
    index = faiss.read_index("faiss.index")
    with open("documents.pkl", "rb") as f:
        documents = pickle.load(f)
    return index, documents
