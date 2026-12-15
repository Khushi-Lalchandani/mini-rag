import faiss
import numpy as np

class VectorState:

    def __init__(self, dimension):
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks = []

    def add_embeddings(self, embedded_chunks):
        vectors = np.array(
            [chunk["embedding"] for chunk in embedded_chunks],
            dtype=np.float32
        )

        # Normalize vectors for cosine similarity
        faiss.normalize_L2(vectors)

        # Add vectors to FAISS index
        self.index.add(vectors)

        # Keep original text and page metadata
        self.chunks.extend(embedded_chunks)

        print(f"Stored {self.index.ntotal} vectors")

    def search(self, query_embedding, top_k=3):
        # Check whether the index contains any vectors
        if self.index.ntotal == 0:
            return []

        query_vector = np.array(
            [query_embedding],
            dtype=np.float32
        )

        faiss.normalize_L2(query_vector)

        k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(query_vector, k)

        results = []

        for score, index in zip(scores[0], indices[0]):
            if index == -1:
                continue

            results.append({
                "page": self.chunks[index]["page"],
                "text": self.chunks[index]["text"],
                "score": float(score)
            })

        return results
