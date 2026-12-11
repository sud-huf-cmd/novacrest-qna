# Import necessary libraries
from flask import Flask, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import traceback
import os

# Import RAG utility functions
from rag_utils import retrieve, rag

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

EMBED_MODEL = "BAAI/bge-base-en-v1.5"

# Resolve absolute path inside Docker container /app
base_dir = os.path.dirname(os.path.abspath(__file__))
VECTORSTORE_PATH = os.path.join(base_dir, "faiss_index")

print(f"[BACKEND INIT] Looking for FAISS index at: {VECTORSTORE_PATH}")
if not os.path.exists(VECTORSTORE_PATH):
    print(f"[WARNING] Path {VECTORSTORE_PATH} does not exist!")
    # Fallback to local reference check
    print(f"Current working directory contains: {os.listdir(base_dir)}")

# ---------------------------------------------------------
# Initialize the Flask application
# ---------------------------------------------------------

rag_api = Flask("NovaCrest API")

@rag_api.errorhandler(Exception)
def handle_exception(e):
    print("!!! BACKEND ERROR DETECTED !!!")
    tb = traceback.format_exc()
    print(tb)
    return jsonify({
        "error": str(e),
        "traceback": tb
    }), 500

# ---------------------------------------------------------
# Load the embedding model
# ---------------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

# ---------------------------------------------------------
# Load the saved FAISS vector store
# ---------------------------------------------------------

try:
    vectorstore = FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    print(f"Vectors stored: {vectorstore.index.ntotal}")
except Exception as e:
    print(f"[CRITICAL ERROR] Failed to load FAISS index from {VECTORSTORE_PATH}: {str(e)}")
    raise e

# ---------------------------------------------------------
# Default route
# ---------------------------------------------------------

@rag_api.get("/")
def home():
    return "Welcome to the NovaCrest AG API!"

@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    data = request.get_json()
    query = data["query"]
    k = data.get("k", 2)
    chunks = retrieve(query=query, k=k, vectorstore=vectorstore)
    return jsonify({
        "query": query,
        "k": k,
        "relevant_chunks": chunks
    })

@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    data = request.get_json()
    query = data["query"]
    k = data.get("k", 2)
    model_name = data.get("model_name", "gpt-4o-mini")
    temperature = data.get("temperature", 0.0)
    top_p = data.get("top_p", 1.0)
    max_tokens = data.get("max_tokens", 512)

    # Retrieve keys from payload
    openai_api_key = data.get("openai_api_key")
    openai_api_base = data.get("openai_api_base")

    answer, chunks = rag(
        query=query,
        k=k,
        model_name=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        vectorstore=vectorstore,
        openai_api_key=openai_api_key,
        openai_api_base=openai_api_base
    )

    return jsonify({
        "query": query,
        "k": k,
        "model_name": model_name,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "relevant_chunks": chunks,
        "answer": answer
    })

@rag_api.post("/v1/answer")
def answer():
    data = request.get_json()
    query = data["query"]
    k = data.get("k", 2)
    model_name = data.get("model_name", "gpt-4o-mini")
    temperature = data.get("temperature", 0.0)
    top_p = data.get("top_p", 1.0)
    max_tokens = data.get("max_tokens", 512)

    openai_api_key = data.get("openai_api_key")
    openai_api_base = data.get("openai_api_base")

    generated_answer, _ = rag(
        query=query,
        k=k,
        model_name=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        vectorstore=vectorstore,
        openai_api_key=openai_api_key,
        openai_api_base=openai_api_base
    )

    return jsonify({
        "answer": generated_answer
    })

if __name__ == "__main__":
    rag_api.run(debug=True)
