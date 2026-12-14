# NeuroScholar AI

**A document-grounded AI research assistant for neuroscience and biomedical literature.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![RAG](https://img.shields.io/badge/Architecture-RAG-2563EB)
![ChromaDB](https://img.shields.io/badge/Vector%20Database-ChromaDB-555555)
![RAGAS](https://img.shields.io/badge/Evaluation-RAGAS-555555)

[Source code](https://github.com/ash-sha/NeuroScholarAI) · [Live demo](https://neuroscholarai.streamlit.app)

## 1. Overview

NeuroScholar AI is an end-to-end Retrieval-Augmented Generation (RAG) application that allows users to explore neuroscience and biomedical research documents through natural language questions. It combines PDF processing, semantic embeddings, vector retrieval and large language model (LLM) inference to generate answers grounded in a selected document collection.

The project was developed as a hands-on exploration of generative AI engineering, with the core RAG pipeline implemented directly in Python rather than through an LLM orchestration framework. The objective is to understand the individual components of RAG, from document ingestion and retrieval to answer generation, evaluation and deployment.

## 2. Problem statement

Scientific literature is often distributed across lengthy PDF documents. Manually identifying relevant passages, locating source pages and synthesising information can be time-consuming. General-purpose LLMs can also produce unsupported answers when they lack access to the relevant literature.

NeuroScholar AI addresses this by retrieving relevant document passages before generating a response, retaining source metadata and exposing the retrieved context so users can inspect the evidence themselves. Grounding reduces reliance on model knowledge alone, but does not guarantee factual accuracy.

## 3. Key features

- **Multi-document ingestion:** process a collection of neuroscience and biomedical PDFs.
- **OCR fallback:** extract text from pages without readable embedded text using Tesseract OCR.
- **Overlapping text chunks:** split documents into manageable passages while preserving surrounding context.
- **Semantic search:** generate dense embeddings and retrieve relevant passages using ChromaDB.
- **Persistent vector storage:** reuse precomputed document embeddings across application sessions.
- **Grounded answer generation:** instruct the LLM to answer from retrieved context and acknowledge insufficient evidence.
- **Source traceability:** retain original filenames and page numbers, with an expandable view of retrieved text.
- **Interactive chatbot:** Streamlit interface with session-based chat history and a clear-chat option.
- **Custom PDF upload:** accept a maximum of one PDF at a time, create a temporary index and allow questions against that document.
- **Dataset dashboard:** display indexed document count, indexed page count, chunk count, source filenames, embedding model, embedding dimensions and generation model.
- **RAGAS evaluation:** assess retrieval and generation quality using reference-based and context-based metrics.

## 4. System architecture

```mermaid
flowchart TD
    subgraph Indexing[Document indexing]
        A[Neuroscience and biomedical PDFs] --> B[PyMuPDF text extraction]
        B --> C{Embedded text available?}
        C -->|Yes| E[Page text and source metadata]
        C -->|No| D[Tesseract OCR]
        D --> E
        E --> F[Overlapping word-based chunks]
        F --> G[Sentence Transformer embeddings]
        G --> H[(Persistent ChromaDB)]
    end
    subgraph Application[Streamlit application]
        U[User] --> I[Chat interface]
        U --> J[Optional single PDF upload]
        J --> K[Extract, chunk and embed]
        K --> L[(Temporary ChromaDB index)]
        I --> M[Query embedding]
        M --> N[Semantic retrieval from active dataset]
        H --> N
        L --> N
        N --> O[Retrieved passages and source metadata]
        O --> P[Prompt construction]
        I --> P
        P --> Q[LLM: Ollama locally or Groq in cloud]
        Q --> R[Answer and citations]
        R --> I
    end
    subgraph Evaluation[Offline evaluation]
        S[Verified questions and references] --> T[RAGAS metrics]
        O --> T
        R --> T
    end
```

The default dataset is indexed before the application starts. A user-uploaded PDF creates a separate temporary collection and does not modify the original persistent index. The application uses the selected dataset for retrieval, rather than merging both collections.

## 5. Technical implementation

| Stage | Implementation |
| --- | --- |
| PDF extraction | PyMuPDF, page-by-page text extraction |
| OCR | Tesseract, pytesseract and Pillow for textless pages |
| Chunking | Fixed-size word windows, 100 words with 10-word overlap |
| Embedding model | `Qwen/Qwen3-Embedding-0.6B` via Sentence Transformers |
| Embedding dimensions | 1,024 in the original configuration |
| Vector database | ChromaDB persistent collection |
| Retrieval | Dense semantic search, Top-K = 3 |
| Local generation | Llama 3.2 served through Ollama |
| Cloud generation option | Groq API, `openai/gpt-oss-20b` |
| Frontend | Streamlit |
| Evaluation | RAGAS; optional source-page retrieval metrics |
| Deployment target | Streamlit Community Cloud, GitHub-based deployment |

### Document ingestion and indexing

Each PDF is processed page by page. Embedded text is extracted directly where available; OCR is used when no readable text is returned. The pipeline preserves the filename and one-based page number. Text is divided into 100-word chunks, with a 10-word overlap between adjacent chunks from the same page. Whitespace is normalised by word splitting; natural language is retained rather than removing stop words.

Each chunk is encoded as a normalised dense vector, then stored with its text and metadata in ChromaDB. The prebuilt index avoids repeating document embedding generation for every question.

### Retrieval and answer generation

A user query is encoded with the same embedding model, using its query prompt. ChromaDB returns the three nearest passages from the active collection. The backend constructs a prompt containing the question, retrieved text and source information. The LLM is instructed to answer using the supplied context and cite relevant filenames and page numbers. The interface displays the answer and the retrieved evidence separately.

### Custom PDF processing

The uploader accepts one PDF at a time. It reuses the ingestion, chunking and embedding pipeline to build a temporary collection. A content hash helps identify whether the uploaded file has changed, preventing repeated indexing on routine Streamlit reruns. Changing or removing the upload resets the conversation; removing it restores the default corpus. The temporary collection is not added to the persistent default database.

## 6. Dataset and configuration

The original development corpus consists of neuroscience and biomedical PDF documents. The initial indexing run produced the following reported statistics:

| Property | Original development configuration |
| --- | --- |
| Indexed chunks | 4,649 |
| Chunk size | 100 words |
| Chunk overlap | 10 words |
| Embedding dimensions | 1,024 |
| Retrieved chunks per question | 3 |
| Collection name | `neuroscience_collection` |
| Persistent database directory | `vector_db/` |
| Maximum concurrent uploaded files | 1 |

Document and page counts are calculated dynamically in the application from indexed metadata. These figures represent indexed pages, not necessarily every page in the original PDFs. Chunk count and model dimensions may differ if the corpus or embedding model changes.

Example chunk record:

```python
{
    "Source": "example_research_paper.pdf",
    "Page_no": 5,
    "Text": "Extracted passage from the document..."
}
```

Only include research documents and derived indexes that you have permission to redistribute. Public accessibility does not automatically grant redistribution rights; the vector database contains extracted document text as well as embeddings.

## 7. Repository structure

```text
NeuroScholarAI/
├── app.py                 # Streamlit interface
├── Rag_backend.py         # Ingestion, embeddings, retrieval and generation
├── Rag_evaluation.py      # Evaluation script (filename may differ in lowercase)
├── requirements.txt       # Application Python dependencies
├── packages.txt           # Linux system dependencies for OCR
├── .gitignore             # Excludes secrets and local artefacts
├── README.md              # Project documentation
├── data/                  # Approved source PDFs
└── vector_db/             # Compatible prebuilt ChromaDB index
```

Suggested supporting folders as the project matures: `assets/` for screenshots and architecture illustrations, and `evaluation/` for verified reference datasets and evaluation reports. Large or non-redistributable data should remain outside the public repository.

## 8. Installation and local usage

### Prerequisites

- Python (3.12 is a suggested deployment environment; use a version compatible with your tested dependencies)
- Git
- Tesseract OCR
- Ollama for local generation, or a Groq API key for hosted generation
- A compatible prebuilt vector index or source PDFs to build one

### Clone and install

```bash
git clone https://github.com/ash-sha/NeuroScholarAI.git
cd NeuroScholarAI
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1` instead.

The application dependencies should include:

```text
streamlit
sentence-transformers
chromadb
pymupdf
pytesseract
pillow
ollama
groq
```

Keep only the provider dependencies and other packages actually imported by the backend. Pin tested package versions for reproducibility, especially ChromaDB, to avoid database compatibility issues.

Install Tesseract on macOS:

```bash
brew install tesseract
```

For Ubuntu/Debian:

```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr
```

### Option A: Local inference using Ollama

Install Ollama from [ollama.com](https://ollama.com/), start it, and download the generation model:

```bash
ollama pull llama3.2
```

Use the original Ollama-based backend and configure `LLM_MODEL = "llama3.2"` in `app.py`. Ollama must be running while the application is in use.

### Option B: Cloud inference using Groq

Create an API key at [Groq Console](https://console.groq.com/keys). Configure the backend generation function to use the Groq SDK, and set `LLM_MODEL = "openai/gpt-oss-20b"` in `app.py` (or another currently available model).

For Streamlit, create `.streamlit/secrets.toml` locally:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

The Groq client can read the `GROQ_API_KEY` environment variable. For a standalone Python script outside Streamlit, export the variable separately:

```bash
export GROQ_API_KEY="your_groq_api_key"
```

The cloud option requires the Groq-backed implementation of the generation function; changing only the model string in the Ollama implementation will not work. Never commit real credentials.

### Prepare the default dataset

Place approved PDFs inside `data/`. If a compatible prebuilt database is not available, run the backend's indexing entry point from the project root:

```bash
python Rag_backend.py
```

The backend creates the collection when it is empty; exit its interactive prompt once indexing completes. When adding or changing source PDFs, explicitly rebuild or update the index. The existing empty-collection check does not detect corpus changes automatically.

Use the exact same embedding model and compatible ChromaDB version for indexing and retrieval. Switching to a smaller embedding model requires rebuilding the index and updating query encoding accordingly.

### Launch the application

```bash
streamlit run app.py
```

Open `http://localhost:8501` (or the address shown by Streamlit). Select the default dataset or upload one PDF, enter a question, and expand **Retrieved sources** to inspect the evidence.

## 9. RAG evaluation

The project uses RAGAS to evaluate the quality of both retrieval and generated answers, rather than relying solely on subjective inspection.

| Metric | What it measures |
| --- | --- |
| Context Precision | Whether relevant retrieved passages are ranked ahead of irrelevant ones |
| Context Recall | The proportion of reference-answer claims supported by the retrieved context |
| Faithfulness | The proportion of generated-answer claims supported by the retrieved context |
| Factual Correctness | Agreement between generated-answer and reference-answer claims; commonly expressed as F1 |

These metrics are generally reported on a 0 to 1 scale. High precision alone does not imply that retrieval covers all the information necessary to answer the question.

### Evaluation procedure

1. Select questions directly from the indexed documents.
2. Write and manually verify reference answers, recording the source filename and page number.
3. Retrieve individual chunks using the configured embedding model and Top-K.
4. Generate an answer using the same retrieval and prompt construction as the application.
5. Pass the question, reference, retrieved chunk list and generated answer to RAGAS.
6. Record per-question scores, aggregate results and inspect low-scoring examples.
7. Test unanswerable questions separately for appropriate abstention and unsupported claims.

Example evaluation record (illustrative, not an actual corpus annotation):

```json
{
  "question": "A question derived from an indexed research paper",
  "reference": "A manually verified answer supported by the paper",
  "source": "example_research_paper.pdf",
  "page": 5
}
```

Install the evaluation dependencies in addition to the application requirements:

```bash
pip install ragas openai instructor
```

Run the RAGAS version of the evaluation script using its actual filename:

```bash
python Rag_evaluation.py
```

The local judge can connect to Ollama through its OpenAI-compatible endpoint (`http://localhost:11434/v1`). Structured JSON output is required by the RAGAS collections API. Use a compatible judge configuration and preferably a stronger, separate evaluation model. Evaluation judgements should be spot-checked manually.

### Evaluation status

An initial RAGAS run has completed successfully. However, the question and reference answer were not sufficiently aligned with the indexed literature. That run is an exploratory diagnostic, not a validated performance benchmark. Reliable aggregate scores have not yet been established and should be published only after evaluating a representative, document-grounded test set.

The planned benchmark uses at least 20 manually verified answerable questions and a separate set of unanswerable questions. Retrieval experiments will compare Top-K values, chunk sizes, overlap and alternative embedding or reranking approaches using a fixed evaluation set. Optional additional metrics include page-level Hit Rate, MRR and retrieval/generation latency.

## 10. Cloud deployment

The intended portfolio deployment uses Streamlit Community Cloud for the user interface and Groq for hosted generation. Local Ollama is not automatically accessible from the cloud.

1. Test the Groq-backed application locally.
2. Prepare a compatible, redistributable vector index, or configure a reproducible indexing process.
3. Include `requirements.txt` and a `packages.txt` containing `tesseract-ocr`.
4. Push the approved application files to GitHub.
5. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) and create an app from `ash-sha/NeuroScholarAI`, branch `main`, entry point `app.py`.
6. Set the tested Python version and add `GROQ_API_KEY` under **Advanced settings → Secrets**.
7. Deploy, inspect logs and verify both the default corpus and single-PDF upload with a public browser session.

If the original embedding model exceeds hosting memory limits, a smaller model such as `all-MiniLM-L6-v2` can be considered. Rebuild all document embeddings and adjust query encoding before deploying it; embeddings from different models must not be mixed. Hosting quotas and available model identifiers may change.

For updates, commit and push tested changes to GitHub. Streamlit can redeploy from the connected repository. See the [official deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## 11. Security, privacy and limitations

- Never commit `.streamlit/secrets.toml`, `.env` or API keys. Exclude them using `.gitignore`.
- Do not upload patient records, confidential clinical information or other sensitive documents. Hosted inference sends the retrieved text and question to an external provider.
- Uploaded files use temporary indexing, but this is not a guarantee of secure deletion or production-grade tenant isolation.
- Restrict PDF size, processing time and public request rates before exposing the application to unrestricted traffic.
- Retrieved documents can contain misleading content or prompt-injection instructions; additional defensive controls are needed for public use.
- OCR can miss or misread text, especially on mixed-content or low-quality scanned pages. Tables, figures and images are not fully understood by this text-based pipeline.
- Each question is processed independently. Chat history is displayed but is not used as conversational context for the LLM.
- Citations are generated from retrieved metadata and should be verified against the source passages; the system does not independently validate every citation.
- RAGAS scores depend on reference quality and judge reliability. RAG reduces but does not eliminate hallucinations.

## 12. Future improvements

| Priority | Enhancement |
| --- | --- |
| 1 | Complete a validated RAGAS benchmark and publish reproducible results |
| 2 | Compare chunk sizes, overlap, Top-K and embedding models |
| 3 | Introduce hybrid search (BM25 + dense retrieval) and cross-encoder reranking |
| 4 | Add conversational memory, query rewriting and improved citation validation |
| 5 | Improve PDF structure extraction, OCR and table handling |
| 6 | Add incremental indexing, automated tests, Docker, CI/CD and monitoring |
| 7 | Explore agentic literature discovery and multi-document research workflows |

These enhancements are planned, not implemented features of the current application.

## 13. Learning outcomes

This project demonstrates practical experience in end-to-end RAG development, document preprocessing, embedding generation, vector databases, semantic retrieval, prompt construction, LLM inference, interactive application development and automated RAG evaluation. It also highlights the engineering trade-offs between retrieval coverage, answer faithfulness, model size, inference latency and deployment resources.

## 14. Author and references

Developed by Aswath as an independent generative AI and document intelligence portfolio project.

[GitHub profile](https://github.com/ash-sha) · [Project repository](https://github.com/ash-sha/NeuroScholarAI)

Technical documentation: [Sentence Transformers](https://sbert.net/) · [Qwen3 Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) · [ChromaDB](https://docs.trychroma.com/) · [PyMuPDF](https://pymupdf.readthedocs.io/) · [Ollama](https://ollama.com/) · [Groq](https://console.groq.com/docs) · [Streamlit](https://docs.streamlit.io/) · [RAGAS](https://docs.ragas.io/)

## 15. Licence and disclaimer

Source code licensing and document redistribution permissions are separate matters. See the repository's `LICENSE` file if one is provided; individual research papers remain subject to their original terms.

NeuroScholar AI is intended for educational and research assistance only. It is not a medical device and must not be used for clinical diagnosis, treatment decisions or as a substitute for professional medical advice. Users should verify generated answers against the original scientific literature.
