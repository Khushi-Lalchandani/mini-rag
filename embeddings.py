import ollama

MODEL = "nomic-embed-text"

def generate_embedding(text):
    response = ollama.embed(
        model=MODEL,
        input=text
    )

    return response["embeddings"][0]


def generate_embeddings(chunks):
    embedded_chunks = []

    for chunk in chunks:
        vector = generate_embedding(chunk["text"])

        embedded_chunks.append({
            "page": chunk["page"],
            "text": chunk["text"],
            "embedding": vector
        })

    return embedded_chunks


# if __name__ == "__main__":
#     sample_text = "Machine learning is a subset of artificial intelligence."

#     vector = generate_embedding(sample_text)

#     print("Embedding dimensions:", len(vector))
#     print("First 10 values:", vector[:10])



from pdf_processor import extract_text, create_chunks


if __name__ == "__main__":
    pages = extract_text("data/rag-testing.pdf")

    chunks = create_chunks(pages)

    embedded_chunks = generate_embeddings(chunks)

    print("Total chunks:", len(embedded_chunks))

    for chunk in embedded_chunks[:2]:
        print("\nPage:", chunk["page"])
        print("Text:", chunk["text"][:100])
        print("Vector dimensions:", len(chunk["embedding"]))
