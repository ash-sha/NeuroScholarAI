from pypdf import PdfReader
import ollama
from sentence_transformers import SentenceTransformer
import chromadb
from pathlib import Path
import pymupdf
import pytesseract
from PIL import Image
import torch
from groq import Groq
import os


device = "mps" if torch.backends.mps.is_available() else "cpu"

def get_text(folder_path):
    all_pages = []
    for file in sorted(Path(folder_path).glob("*.pdf")):
        print(f"\nProcessing: {file.name}", flush=True)
        with pymupdf.open(file) as reader:
            for page_no, page in enumerate(reader):
                print(
                    f"Reading page {page_no + 1}/{len(reader)}",
                    flush=True
                )
                text = page.get_text().strip()
                if not text:
                    print("Running OCR...", flush=True)
                    pix = page.get_pixmap(dpi=200, alpha=False)
                    image = Image.frombytes(
                        "RGB",
                        (pix.width, pix.height),
                        pix.samples
                    )
                    try:
                        text = pytesseract.image_to_string(
                            image, timeout=30
                        )
                    except RuntimeError as e:
                        print(f"OCR failed: {e}")
                        continue
                    print("OCR completed")

                if text.strip():
                    all_pages.append({
                        "Source": file.name,
                        "Page_no": page_no + 1,
                        "Text": text.strip()
                    })
        print(f"Completed: {file.name}")
    return all_pages


def chunk_text(all_pages):
    chunk_size = 100  # Number of words per chunk
    overlap = 10  # Number of overlapping words
    step = chunk_size - overlap
    chunked_data = []

    for item in all_pages:
        words = item["Text"].split()

        for i in range(0, len(words), step):
            chunk = " ".join(words[i: i + chunk_size])
            chunked_data.append({
                "Source": item["Source"],
                "Page_no": item["Page_no"],
                "Text": chunk
            })

            if i + chunk_size >= len(words):
                break
    return chunked_data


def get_embeddings(chunked_data,model):
    texts = [chunk["Text"] for chunk in chunked_data]
    rag_embeddings = model.encode(texts, normalize_embeddings=True,show_progress_bar=True,batch_size=16)
    return rag_embeddings,texts


def chroma_storage(chunked_data,texts,embeddings,dbpath):
    chroma_client = chromadb.PersistentClient(path=dbpath)
    collection = chroma_client.get_or_create_collection(
        name="my_collection",
        embedding_function=None
    )

    collection.upsert(
        ids=[str(i) for i in range(len(chunked_data))],
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=[
            {
                "Source": chunk["Source"],
                "Page_no": chunk["Page_no"]
            }
            for chunk in chunked_data
        ]
    )
    return collection


def retrieve_embeddings(query,model):
    return model.encode(
        [query],
        prompt_name="query",
        normalize_embeddings=True
    )


def chroma_search(query_embedding, collection):

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(3, collection.count())
    )
    context = "\n\n".join(
        f"Source: {meta.get('Source', 'Unknown')}\n"
        f"Page: {meta['Page_no']}\n"
        f"{text}"
        for text, meta in zip(
            results["documents"][0],
            results["metadatas"][0]
        )
    )
    return context


from groq import Groq

def ollama_search(query, llm_model, context):
    client = Groq(api_key=os.environ["GROQ_API_KEY"])

    response = client.chat.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "system",
                "content": """
                Answer only using the supplied context.
                Cite filenames and page numbers.
                If information is unavailable, say so.
                Provide educational information only.
                """
            },
            {
                "role": "user",
                "content": f"""
                Context: {context}
                Question: {query}
                """
            }
        ],
        temperature=0.1,
        max_completion_tokens=2048
    )

    return response.choices[0].message.content


def main():
    folder_path = "./data"
    dbpath = "./vector_db"
    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B",device=device)
    print("Device: ", device)
    llm_model = "llama3.2"
    client = chromadb.PersistentClient(path=dbpath)

    vectordb = client.get_or_create_collection(
        name="my_collection",
        embedding_function=None
    )

    if vectordb.count() == 0:
        all_pages = get_text(folder_path)
        print("Chunking documents...")
        chunks = chunk_text(all_pages)
        if not chunks:
            raise ValueError("No readable PDF content found.")
        print(f"Generating embeddings for {len(chunks)} chunks...")
        embeddings, texts = get_embeddings(chunks, model)
        print("Storing embeddings in ChromaDB...")
        vectordb = chroma_storage(
            chunks, texts, embeddings, dbpath
        )

    while True:
        query = input("\nAsk a question: ")
        if query.lower() == "exit":
            break
        query_embedding = retrieve_embeddings(query, model)
        context = chroma_search(query_embedding, vectordb)
        answer = ollama_search(query, llm_model, context)
        print(answer)


if __name__ == "__main__":
    main()