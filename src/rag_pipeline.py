
import numpy as np
import faiss
from google import genai


def retrieve_context(query, model, index, chunks, top_k=3):

    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    distances, indices = index.search(query_embedding, top_k)

    retrieved_chunks = [
        chunks[idx] for idx in indices[0]
    ]

    return retrieved_chunks


def generate_answer(query, model, index, chunks, client):

    retrieved_chunks = retrieve_context(
        query, model, index, chunks
    )

    context = "\\n\\n".join(retrieved_chunks)

    prompt = f"""
    You are a Technical Training Assistant.
    Answer using only the given PDF context.
    If information is unavailable, say so clearly.

    Context:
    {context}

    Question:
    {query}

    Answer:
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text
