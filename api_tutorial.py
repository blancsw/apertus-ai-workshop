"""
Apertus API Tutorial - Step by Step
====================================

This script demonstrates each Infomaniak AI API individually.
Perfect for walking through during a workshop!

Run with: python api_tutorial.py [step]
    step 1: Chat API
    step 2: Embeddings API
    step 3: Reranker API
    step 4: All together
"""

import os
import sys
import dotenv
import requests
from openai import OpenAI

# Setup
dotenv.load_dotenv()
TOKEN = os.environ.get("TOKEN")
PRODUCT_ID = os.environ.get("PRODUCT_ID")
BASE_URL = f"https://api.infomaniak.com/2/ai/{PRODUCT_ID}"
HEADERS = {
    "accept": "application/json",
    "Content-Type": "application/json",
    "Authorization": f"Bearer {TOKEN}"
}


def step1_chat_api():
    """
    STEP 1: Chat API with Apertus
    =============================

    Apertus is a Swiss-made 70B parameter LLM, optimized for:
    - Multilingual support (DE/FR/IT/EN)
    - Instruction following
    - Swiss data sovereignty

    Uses OpenAI-compatible API!
    """
    print("""
    ╔═══════════════════════════════════════════════════════════════╗
    ║  STEP 1: APERTUS CHAT API                                     ║
    ╚═══════════════════════════════════════════════════════════════╝

    Model: swiss-ai/Apertus-70B-Instruct-2509
    Protocol: OpenAI-compatible

    Features:
    - 70B parameters
    - Multilingual (DE/FR/IT/EN)
    - Swiss data sovereignty
    - Streaming support
    """)

    client = OpenAI(
        base_url=f"{BASE_URL}/openai/v1",
        api_key=TOKEN
    )

    print("Example 1: Simple completion\n")
    print("-" * 40)

    response = client.chat.completions.create(
        model="swiss-ai/Apertus-70B-Instruct-2509",
        temperature=0.3,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What makes Swiss chocolate special? Answer in 2 sentences."}
        ]
    )
    print(f"Response: {response.choices[0].message.content}\n")

    print("\nExample 2: Streaming (better UX)\n")
    print("-" * 40)

    stream = client.chat.completions.create(
        model="swiss-ai/Apertus-70B-Instruct-2509",
        temperature=0.3,
        stream=True,
        messages=[
            {"role": "user", "content": "Name 3 Swiss mountains. Be brief."}
        ]
    )

    print("Response: ", end="")
    for chunk in stream:
        if len(chunk.choices) > 0 and chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
    print("\n")

    print("""
    Key parameters:
    - temperature: 0.0-1.0 (lower = more deterministic)
    - max_tokens: limit response length
    - stream: True for real-time output
    """)


def step2_embeddings_api():
    """
    STEP 2: Embeddings API
    ======================

    Embeddings convert text to numerical vectors.
    Similar texts = similar vectors.

    Use cases:
    - Semantic search
    - Clustering
    - Recommendations
    """
    print("""
    ╔═══════════════════════════════════════════════════════════════╗
    ║  STEP 2: EMBEDDINGS API                                       ║
    ╚═══════════════════════════════════════════════════════════════╝

    Model: Qwen/Qwen3-Embedding-8B
    Protocol: OpenAI-compatible

    Modes:
    - "index": For documents (what you're storing)
    - "query": For search queries (what you're looking for)
    """)

    def get_embedding(text, mode="index"):
        response = requests.post(
            f"{BASE_URL}/openai/v1/embeddings",
            headers=HEADERS,
            json={
                "model": "Qwen/Qwen3-Embedding-8B",
                "mode": mode,
                "input": text
            }
        )
        return response.json()["data"][0]["embedding"]

    def cosine_sim(a, b):
        import numpy as np
        a, b = np.array(a), np.array(b)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    # Demo documents
    docs = [
        "The Matterhorn is a famous Swiss mountain",
        "Swiss watches are known for precision",
        "Chocolate from Switzerland is delicious",
        "The Alps have beautiful hiking trails"
    ]

    print("Indexing 4 documents...")
    doc_embeddings = [get_embedding(doc, "index") for doc in docs]
    print(f"Embedding dimension: {len(doc_embeddings[0])}\n")

    # Query
    query = "mountain hiking in Switzerland"
    print(f'Query: "{query}"\n')
    query_emb = get_embedding(query, "query")

    # Calculate similarities
    print("Similarity scores:")
    print("-" * 50)
    scores = []
    for i, (doc, emb) in enumerate(zip(docs, doc_embeddings)):
        sim = cosine_sim(query_emb, emb)
        scores.append((sim, doc))
        print(f"  {sim:.4f}  |  {doc}")

    print("\nBest match:", max(scores)[1])
    print("""
    Why two modes (index vs query)?
    - Asymmetric retrieval: queries are short, docs are long
    - Different embeddings optimize for this asymmetry
    - Always use "query" for user queries!
    """)


def step3_reranker_api():
    """
    STEP 3: Reranker API
    ====================

    Rerankers use cross-attention to compare query-document pairs.
    More accurate than embeddings but slower (use after initial retrieval).
    """
    print("""
    ╔═══════════════════════════════════════════════════════════════╗
    ║  STEP 3: RERANKER API                                         ║
    ╚═══════════════════════════════════════════════════════════════╝

    Model: BAAI/bge-reranker-v2-m3
    Protocol: Cohere-compatible

    Why use a reranker?
    - Embeddings: fast, approximate (bi-encoder)
    - Reranker: slower, precise (cross-encoder)

    Best practice: Embed -> Retrieve top 10 -> Rerank -> Use top 3
    """)

    query = "best places to ski in winter"
    documents = [
        "Switzerland has excellent ski resorts in the Alps",
        "Swiss chocolate is made from high-quality cocoa",
        "The Geneva lake is perfect for summer swimming",
        "Zermatt offers world-class skiing near the Matterhorn",
        "Swiss watches are precision-engineered timepieces"
    ]

    print(f'Query: "{query}"\n')
    print("Documents to rerank:")
    for i, doc in enumerate(documents):
        print(f"  [{i}] {doc}")

    response = requests.post(
        f"{BASE_URL}/cohere/v2/rerank",
        headers=HEADERS,
        json={
            "model": "BAAI/bge-reranker-v2-m3",
            "query": query,
            "documents": documents,
            "top_n": 3
        }
    )

    results = response.json()["results"]

    print("\nReranked results (top 3):")
    print("-" * 50)
    for r in results:
        print(f"  Score: {r['relevance_score']:.4f}")
        print(f"  Doc:   {documents[r['index']]}")
        print()

    print("""
    Notice how the reranker:
    - Puts skiing-related docs at the top
    - Gives low scores to unrelated docs (chocolate, watches)
    - Understands context better than keyword matching
    """)


def step4_all_together():
    """
    STEP 4: Full RAG Pipeline
    =========================

    Combining all three APIs for a complete solution.
    """
    print("""
    ╔═══════════════════════════════════════════════════════════════╗
    ║  STEP 4: PUTTING IT ALL TOGETHER                              ║
    ╚═══════════════════════════════════════════════════════════════╝

    RAG Pipeline:
    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
    │  EMBEDDINGS │ -> │  RERANKER   │ -> │   APERTUS   │
    │  (retrieve) │    │  (refine)   │    │  (generate) │
    └─────────────┘    └─────────────┘    └─────────────┘

    Run the full demo:
        python rag_demo.py
    """)
    print("\nThis combines all three APIs:")
    print("1. Embed your knowledge base documents")
    print("2. When user asks a question:")
    print("   a. Embed the query")
    print("   b. Find similar documents (cosine similarity)")
    print("   c. Rerank top candidates for precision")
    print("   d. Generate answer with Apertus + context")
    print("\nSee rag_demo.py for the complete implementation!")


def main():
    if not TOKEN:
        print("ERROR: Set TOKEN in .env file")
        return

    steps = {
        "1": step1_chat_api,
        "2": step2_embeddings_api,
        "3": step3_reranker_api,
        "4": step4_all_together
    }

    if len(sys.argv) > 1 and sys.argv[1] in steps:
        steps[sys.argv[1]]()
    else:
        print("""
    Apertus API Tutorial
    ====================

    Usage: python api_tutorial.py [step]

    Steps:
        1 - Chat API (Apertus-70B)
        2 - Embeddings API (Qwen3-Embedding)
        3 - Reranker API (Qwen3-Reranker)
        4 - Full RAG pipeline overview

    Example: python api_tutorial.py 1
        """)

        # Run all steps
        input("Press Enter to run all steps...")
        for step_fn in steps.values():
            step_fn()
            input("\n[Press Enter for next step...]\n")


if __name__ == "__main__":
    main()