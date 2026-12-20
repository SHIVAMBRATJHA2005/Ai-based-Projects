import os
import yaml
import chromadb
from dotenv import load_dotenv
from google import genai

load_dotenv()

CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "rag_docs"
PROMPT_PATH = "src/prompts/rag_prompt.yaml"

def load_prompt():
    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def ask_rag(question: str, top_k: int = 3) -> dict:
    # 1. Retrieve relevant chunks from ChromaDB
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = chroma_client.get_collection(name=COLLECTION_NAME)
    results = collection.query(query_texts=[question], n_results=top_k)

    retrieved_docs = results["documents"][0]
    retrieved_meta = results["metadatas"][0]

    context_blocks = []
    for doc, meta in zip(retrieved_docs, retrieved_meta):
        context_blocks.append(f"}]\n{doc}")
    context = "\n\n---\n\n".join(context_blocks)

    # 2. Load versioned prompt
    prompt_cfg = load_prompt()
    formatted_prompt = prompt_cfg["user_template"].format(
        context=context,
        question=question
    )

    # 3. Call LLM
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=formatted_prompt,
        config={"system_instruction": prompt_cfg["system_prompt"]}
    )

    return {
        "question": question,
        "answer": response.text,
        "sources": list({meta["source"] for meta in retrieved_meta}),
        "prompt_version": prompt_cfg["version"],
        "retrieved_contexts": retrieved_docs
    }

if __name__ == "__main__":
    ans = ask_rag("Summarize the main topic of the document.")
    print(f"Answer (Prompt v{ans['prompt_version']}):\n{ans['answer']}")
    print(f"Sources: {ans['sources']}")