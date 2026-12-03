import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types


BASE_DIR = Path(__file__).resolve().parent
EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"
CHUNK_SIZE = 500
TOP_K = 3


def split_text(text: str, chunk_size: int = CHUNK_SIZE) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
    chunks = []
    for index in range(0, len(paragraphs), 2):
        section = "\n\n".join(paragraphs[index : index + 2])
        chunks.extend(
            section[start : start + chunk_size]
            for start in range(0, len(section), chunk_size)
        )
    return chunks


def get_embeddings(
    client: genai.Client, texts: list[str], task_type: str
) -> np.ndarray:
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    if response.embeddings is None or len(response.embeddings) != len(texts):
        raise RuntimeError("Gemini returned an unexpected number of embeddings.")

    values = [embedding.values for embedding in response.embeddings]
    if any(value is None for value in values):
        raise RuntimeError("Gemini returned an embedding without vector values.")
    return np.asarray(values, dtype=np.float32)


def retrieve_chunks(
    question: str, chunks: list[str], chunk_embeddings: np.ndarray, client: genai.Client
) -> list[str]:
    query_embedding = get_embeddings(
        client, [question], task_type="QUESTION_ANSWERING"
    )[0]
    chunk_norms = np.linalg.norm(chunk_embeddings, axis=1)
    query_norm = np.linalg.norm(query_embedding)
    if query_norm == 0 or np.any(chunk_norms == 0):
        raise RuntimeError("Gemini returned an empty embedding vector.")

    similarities = (chunk_embeddings @ query_embedding) / (
        chunk_norms * query_norm
    )
    best_indices = np.argsort(similarities)[-min(TOP_K, len(chunks)) :][::-1]
    return [chunks[index] for index in best_indices]


def main() -> None:
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        raise SystemExit(
            "Set your Gemini API key in the GEMINI_API_KEY environment "
            "variable or in .env."
        )

    knowledge_path = BASE_DIR / "knowledge.txt"
    document = knowledge_path.read_text(encoding="utf-8")
    chunks = split_text(document)
    if not chunks:
        raise RuntimeError(f"No text was found in {knowledge_path.name}.")

    print("Document loaded successfully!")
    print(f"Document split into {len(chunks)} chunks.")

    client = genai.Client(api_key=api_key)
    chunk_embeddings = get_embeddings(
        client, chunks, task_type="RETRIEVAL_DOCUMENT"
    )

    question = input("Ask a question about the document: ").strip()
    if not question:
        raise SystemExit("Enter a question to search the document.")

    retrieved_chunks = retrieve_chunks(
        question, chunks, chunk_embeddings, client
    )
    context = "\n\n".join(retrieved_chunks)
    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=(
            "Answer the question using only the supplied context. "
            "Do not use outside knowledge. If the context does not contain "
            "the answer, say: "
            "'I couldn't find that information in the knowledge document.'\n\n"
            f"Context:\n{context}\n\nQuestion: {question}"
        ),
    )
    if response.text is None:
        raise RuntimeError("Gemini returned no text response.")
    print(f"\nAnswer: {response.text}")


if __name__ == "__main__":
    main()
