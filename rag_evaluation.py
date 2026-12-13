from Rag_backend import retrieve_embeddings, ollama_search
from sentence_transformers import SentenceTransformer
from ragas.llms import llm_factory
import instructor
from ragas.metrics.collections import (
    ContextPrecision,
    ContextRecall,
    Faithfulness,
    FactualCorrectness
)
from openai import OpenAI
import chromadb

# Initialise embedding model
model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")

# Connect to existing vector database
client = chromadb.PersistentClient(path="./vector_db")
collection = client.get_collection(
    name="my_collection",
    embedding_function=None
)

# Initialise evaluation LLM using Ollama
judge = llm_factory(
    "llama3.2",
    provider="openai",
    client=OpenAI(
        base_url="http://localhost:11434/v1",
        api_key="ollama"
    ),
    mode=instructor.Mode.JSON_SCHEMA,
    temperature=0
)

# Test question and ground truth
query = "What is neuroplasticity?"
reference = "The ability of the nervous system to reorganise its structure and function."

# Retrieval
embedding = retrieve_embeddings(query, model)

results = collection.query(
    query_embeddings=embedding.tolist(),
    n_results=3
)

contexts = results["documents"][0]

# Generation
answer = ollama_search(
    query, "llama3.2", "\n\n".join(contexts)
)

# RAGAS evaluation
precision = ContextPrecision(llm=judge).score(
    user_input=query,
    reference=reference,
    retrieved_contexts=contexts
)

recall = ContextRecall(llm=judge).score(
    user_input=query,
    reference=reference,
    retrieved_contexts=contexts
)

faithfulness = Faithfulness(llm=judge).score(
    user_input=query,
    response=answer,
    retrieved_contexts=contexts
)

correctness = FactualCorrectness(llm=judge).score(
    response=answer,
    reference=reference
)

# Results
print("Question:", query)
print("Answer:", answer)

print("Context Precision:", precision.value)
print("Context Recall:", recall.value)
print("Faithfulness:", faithfulness.value)
print("Factual Correctness:", correctness.value)