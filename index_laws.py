from load_docs import load_pdfs
from vector_store import build_index

# RAG UPGRADE 3: Smarter chunking for legal documents
try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
except ImportError:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=80,
    separators=[
        "\n\nSection",
        "\n\n",
        "\n",
        ". ",
        " "
    ]
)

raw_texts = load_pdfs("data")
print(f"Loaded {len(raw_texts)} raw chunks from load_pdfs")

if raw_texts and isinstance(raw_texts[0], str):
    rechunked = splitter.create_documents(raw_texts)
    texts = rechunked
    print(f"Re-chunked into {len(texts)} legal-aware chunks")
else:
    texts = raw_texts
    print(f"Using {len(texts)} chunks from load_pdfs as-is")

build_index(texts)
print("Index built! faiss.index and documents.pkl updated.")
