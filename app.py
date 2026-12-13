from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
from uuid import uuid4

import chromadb
import streamlit as st
from sentence_transformers import SentenceTransformer
from Rag_backend import (
    get_text, chunk_text, get_embeddings,
    retrieve_embeddings, chroma_search, ollama_search,
)

BASE_DIR = Path(__file__).resolve().parent
COLLECTION_NAME = "my_collection"  # Match your backend
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
LLM_MODEL = "openai/gpt-oss-20b"

st.set_page_config(page_title="NeuroScholar AI", page_icon="🧠", layout="wide")


@st.cache_resource
def load_model():
    return SentenceTransformer(EMBEDDING_MODEL)


@st.cache_resource
def load_default_dataset():
    client = chromadb.PersistentClient(path=str(BASE_DIR / "vector_db"))
    return client.get_collection(COLLECTION_NAME, embedding_function=None)


def index_upload(upload, model, client):
    # Reuse your existing PDF extraction and OCR functions.
    with TemporaryDirectory() as folder:
        path = Path(folder) / Path(upload.name).name
        path.write_bytes(upload.getvalue())
        chunks = chunk_text(get_text(folder))

    if not chunks:
        raise ValueError("No readable text found in this PDF.")

    embeddings, texts = get_embeddings(chunks, model)
    collection = client.create_collection(
        name=f"upload_{uuid4().hex}", embedding_function=None
    )
    try:
        # Batch writes to avoid ChromaDB's maximum batch size.
        for start in range(0, len(chunks), 500):
            end = min(start + 500, len(chunks))
            collection.add(
                ids=[str(i) for i in range(start, end)],
                documents=texts[start:end],
                embeddings=embeddings[start:end].tolist(),
                metadatas=[
                    {"Source": c["Source"], "Page_no": c["Page_no"]}
                    for c in chunks[start:end]
                ],
            )
    except Exception:
        client.delete_collection(collection.name)
        raise
    return collection


def dataset_details(collection):
    metadata = collection.get(include=["metadatas"])["metadatas"] or []
    files = sorted({m["Source"] for m in metadata if m and m.get("Source")})
    pages = {(m["Source"], m["Page_no"]) for m in metadata
             if m and m.get("Source") and m.get("Page_no") is not None}
    st.sidebar.metric("Indexed PDFs", len(files))
    st.sidebar.metric("Indexed pages", len(pages))
    st.sidebar.metric("Document chunks", collection.count())
    with st.sidebar.expander("Source documents"):
        for name in files:
            st.write(name)
        if any(not m or not m.get("Source") for m in metadata):
            st.warning("Some records have no filename metadata.")


st.title("🧠 NeuroScholar AI")
st.caption("Neuroscience and biomedical document research assistant")
st.sidebar.header("Dataset")
upload = st.sidebar.file_uploader("Upload one PDF (optional)", type=["pdf"],
                                  accept_multiple_files=False)

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.dataset_key = None
    st.session_state.upload_collection = None

# A different PDF starts a new conversation and a new temporary index.
key = (upload.name, sha256(upload.getvalue()).hexdigest()) if upload else "default"
try:
    model = load_model()
    if key != st.session_state.dataset_key:
        old = st.session_state.upload_collection
        if upload:
            if "upload_client" not in st.session_state:
                st.session_state.upload_client = chromadb.EphemeralClient()
            with st.spinner("Extracting PDF and generating embeddings..."):
                collection = index_upload(upload, model, st.session_state.upload_client)
            st.session_state.upload_collection = collection
        else:
            collection = load_default_dataset()
            st.session_state.upload_collection = None
        if old is not None:
            st.session_state.upload_client.delete_collection(old.name)
        st.session_state.dataset_key = key
        st.session_state.messages = []
    else:
        collection = st.session_state.upload_collection if upload else load_default_dataset()
except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()

st.sidebar.write(f"**Active dataset:** {upload.name if upload else 'Neuroscience and biomedical PDFs'}")
dataset_details(collection)
st.sidebar.caption(f"Embedding: {EMBEDDING_MODEL}")
st.sidebar.caption(f"Dimensions: {model.get_sentence_embedding_dimension()}")
st.sidebar.caption(f"LLM: {LLM_MODEL} | Top-K: 3")
st.sidebar.warning(
    "For educational and research purposes only. "
    "Do not upload confidential patient records. "
    "Retrieved text is sent to an external AI provider."
)
if st.sidebar.button("Clear chat"):
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "context" in message:
            with st.expander("Retrieved sources"):
                st.text(message["context"])

if collection.count() == 0:
    st.warning("No indexed chunks. Run your backend to build the default dataset.")
    st.stop()

if query := st.chat_input("Ask a question about the active dataset..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving sources and generating answer..."):
                embedding = retrieve_embeddings(query, model)
                context = chroma_search(embedding, collection)
                answer = ollama_search(query, LLM_MODEL, context)
            st.markdown(answer)
            with st.expander("Retrieved sources"):
                st.text(context)
            st.session_state.messages.append({"role": "assistant", "content": answer,
                                              "context": context})
        except Exception as error:
            st.error(f"Unable to generate an answer: {error}")
