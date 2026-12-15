from pdf_processor import extract_text, create_chunks
from embeddings import generate_embeddings,generate_embedding

from vector_state import VectorState

def build_vector_store(pdf_path):

    pages=extract_text(pdf_path)

    chunks=create_chunks(pages)
    print("Total chunks: ",len(chunks))

    embedded_chunks=generate_embeddings(chunks)

    dimension=len(embedded_chunks[0]["embedding"])
    store=VectorState(dimension)

    store.add_embeddings(embedded_chunks)
    return store

def retrive_context(store,question,top_k=3):
    query_embedding=generate_embedding(question)

    results=store.search(query_embedding,top_k)

    return results


if __name__=="__main__":
    store=build_vector_store("data/rag-testing.pdf")
    question=input("\n Ask a question about the document: ")
    results=retrive_context(store,question)
    print("\nRelevant chunks: \n")

    for i,result in enumerate(results,start=1):
        print(f"\nResult {i}")
        print("Page ",result["page"])
        print("Similarity: ",round(result["score"],4))
        print("Text: ",result["text"])