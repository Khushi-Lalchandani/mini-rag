import chunk
from pypdf import PdfReader

def extract_text(pdf_path):
    reader=PdfReader(pdf_path)

    pages=[]
    for page_number, page in enumerate(reader.pages,start=1):
        text=page.extract_text()
        print(text)
        if (text):
            pages.append({
                "page":page_number,
                "text":text
            })

    return pages

# Testing extracting text
# if __name__== "__main__":
#     pages=extract_text("data/rag-testing.pdf")

#     for page in pages:
#         print(f"\n--- page {page['page']} ---")
#         print(page['text'][:500])

# Test creating chunks
def create_chunks(pages,chunk_size=500,overlap=100):
    chunks=[]

    for page in pages:
        text=page["text"]
        start=0

        while start<len(text):
            end=start+chunk_size

            chunk_text=text[start:end]

            if chunk_text.strip():
                chunks.append({
                    "page":page["page"],
                    "text":chunk_text
                })

                start+=chunk_size-overlap

            return chunks



if __name__ == "__main__":
    pages = extract_text("data/rag-testing.pdf")

    chunks = create_chunks(pages)

    print("Total pages:", len(pages))
    print("Total chunks:", len(chunks))

    for index, chunk in enumerate(chunks[:5]):
        print(f"\nChunk {index + 1}")
        print("Page:", chunk["page"])
        print(chunk["text"])
