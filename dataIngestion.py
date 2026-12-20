import os
from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb

DATA_DIR = Path("data")
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "rag_docs"

def load_documents(data_dir: Path):
    docs = []
    for file_path in data_dir.iterdir():
        if file_path.suffix == ".pdf":
            reader = PdfReader(file_path)
            text = "\n".join([page.extract_text() or "" for page in reader.pages])
            docs.append({"source": file_path.name, "text": text})
        elif file_path.suffix in [".txt", ".md"]:
            docs.append({"source": file_path.name, "text": file_path.read_text(encoding="utf-8")})
    return docs

def run_ingestion():
    print("1. Loading documents...")
    raw_docs = load_documents(DATA_DIR)
    if not raw_docs:
        print("No documents found in data/. Add a .pdf or .txt file first.")
        return

    print("2. Splitting into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks, metadatas, ids = [], [], []
    chunk_id = 0

    for doc in raw_docs:
        splits = splitter.split_text(doc["text"])
        for split in splits:
            chunks.append(split)
            metadatas.append({"source": doc["source"]})
            ids.append(f"chunk_{chunk_id}")
            chunk_id += 1

    print(f"3. Storing {len(chunks)} chunks in ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    
    # Reset collection for clean re-ingestion
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
        
    collection = client.create_collection(name=COLLECTION_NAME)
    
    # ChromaDB uses default local sentence-transformer embeddings (all-MiniLM-L6-v2) out of the box!
    collection.add(documents=chunks, metadatas=metadatas, ids=ids)
    print("Ingestion complete!")

if __name__ == "__main__":
    run_ingestion()