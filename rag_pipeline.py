import re
from pdf_processor import extract_text, create_chunks
from embeddings import generate_embeddings, generate_embedding
import ollama
import re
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
[{i}] (Page {chunk["page"]})
{chunk["text"]}
"""

    prompt = f"""
You are a helpful document assistant.
Answer the user's question using ONLY the provided context.

Instructions:
1. Do not use outside knowledge.
2. If the answer is not present in the context, say:
"I couldn't find this information in the document."
3. Keep the answer clear and concise.
4. Cite your sources inline using [1], [2], etc. matching the context numbers.
   Example: Leadership must establish the security policy [1] and provide resources [2].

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
    answer = response.message.content
    citations = extract_citations(answer, context)

    return {
        "answer": answer,
        "citations": citations,
    }

    
def extract_citations(answer, context):
    cited_indices = sorted(set(int(m) for m in re.findall(r"\[(\d+)\]", answer)))
    citations = []
    for idx in cited_indices:
        if 1 <= idx <= len(context):
            chunk = context[idx - 1]
            snippet = chunk["text"].strip().replace("\n", " ")
            if len(snippet) > 150:
                snippet = snippet[:150] + "..."

            citations.append({
                "source_id": idx,
                "page": chunk["page"],
                "score": round(chunk["score"], 3),
                "snippet": snippet,
            })

    # Fallback: if the model didn't cite inline, return all retrieved context chunks
    if not citations:
        for idx, chunk in enumerate(context, start=1):
            snippet = chunk["text"].strip().replace("\n", " ")
            if len(snippet) > 150:
                snippet = snippet[:150] + "..."
            citations.append({
                "source_id": idx,
                "page": chunk["page"],
                "score": round(chunk["score"], 3),
                "snippet": snippet,
            })

    return citations


if __name__ == "__main__":
    store = build_vector_store("data/rag-testing.pdf")

    question = input("\nAsk a question about your PDF: ")

    results = retrieve_context(store, question)
    result = generate_answer(question, results)

    print("\nAnswer:\n")
    print(result["answer"])

    if result["citations"]:
        print("\nSources:")
        for c in result["citations"]:
            print(f"  [{c['source_id']}] Page {c['page']} (score: {c['score']}) — \"{c['snippet']}\"")