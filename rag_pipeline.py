from pdf_processor import extract_text, create_chunks
from embeddings import generate_embeddings, generate_embedding
import ollama

from vector_state import VectorState


def build_vector_store(pdf_path):
    pages = extract_text(pdf_path)

    print("Extracted pages. Creating chunks...")
    chunks = create_chunks(pages)
    print("Total chunks:", len(chunks))

    embedded_chunks = generate_embeddings(chunks)
    print("Building vector store...")

    dimension = len(embedded_chunks[0]["embedding"])
    store = VectorState(dimension)

    store.add_embeddings(embedded_chunks)
    return store


def retrieve_context(store, question, top_k=3):
    query_embedding = generate_embedding(question)
    results = store.search(query_embedding, top_k)
    return results


def generate_answer(question, context):
    context_text = ""
    for i, chunk in enumerate(context, start=1):
        context_text += f"""
        Source {i}
        Page: {chunk["page"]}
        Content: {chunk["text"]}
        """

    prompt = f"""
        You are a helpful document assistant.
        Answer the user's questions using ONLY the provided context.

        Instructions:
        1. Do not use outside knowledge.
        2. If the answer is not present in the context, say:
        "I couldn't find this information in the document."
        3. Keep the answer clear and concise.
        4. Mention the page numbers used for your answer.

        Context:
        {context_text}

        Question:
        {question}

        Answer:
        """

    response = ollama.chat(
        model="qwen2.5:1.5b",
        messages=[{"role": "user", "content": prompt}],
    )
    return response.message.content


if __name__ == "__main__":
    store = build_vector_store("data/rag-testing.pdf")

    question = input("\nAsk a question about your PDF: ")

    results = retrieve_context(store, question)

    answer = generate_answer(question, results)

    print("\nAnswer:\n")
    print(answer)
