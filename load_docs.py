from pypdf import PdfReader
import os

def load_pdfs(folder_path):
    texts = []

    for file in os.listdir(folder_path):
        if file.endswith(".pdf"):
            reader = PdfReader(os.path.join(folder_path, file))

            full_text = ""
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    full_text += page_text + "\n"

            # 🔑 CRITICAL: chunk properly (legal docs need small chunks)
            chunk_size = 800
            overlap = 200

            for i in range(0, len(full_text), chunk_size - overlap):
                chunk = full_text[i:i + chunk_size]
                if len(chunk.strip()) > 100:
                    texts.append(chunk)

    return texts
