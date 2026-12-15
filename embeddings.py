import ollama

MODEL = "nomic-embed-text"
BATCH_SIZE = 32


def generate_embedding(text):
    response = ollama.embed(
        model=MODEL,
        input=text
    )
    return response["embeddings"][0]


def generate_embeddings(chunks):
    embedded_chunks = []
    total = len(chunks)

    print(f"Embedding {total} chunks in batches of {BATCH_SIZE}...")

    for start in range(0, total, BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        texts = [chunk["text"] for chunk in batch]

        response = ollama.embed(
            model=MODEL,
            input=texts
        )

        for chunk, vector in zip(batch, response["embeddings"]):
            embedded_chunks.append({
                "page": chunk["page"],
                "text": chunk["text"],
                "embedding": vector
            })

        done = min(start + BATCH_SIZE, total)
        print(f"  Embedded {done}/{total}")

    return embedded_chunks
