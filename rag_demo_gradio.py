"""
Apertus RAG Demo - Gradio Interface
====================================

Visual demonstration of RAG (Retrieval-Augmented Generation) using Infomaniak's AI APIs:

1. EMBEDDINGS  - Qwen3-Embedding-8B (index/query modes)
2. RERANKER    - Qwen3-Reranker-0.6B (improve search precision)
3. CHAT        - Apertus-70B-Instruct (generate answers)

Author: Swan Blanc, Infomaniak
Workshop: January 13, 2026
"""
import os
import time

import dotenv
import gradio as gr
import numpy as np
import requests
from openai import OpenAI

from swiss_faq import get_documents, FAQ_DATA

# Load environment
dotenv.load_dotenv()
TOKEN = os.environ.get("TOKEN")
if not TOKEN:
    raise ValueError("Please set TOKEN in .env file")

# API Configuration
PRODUCT_ID = os.environ.get("PRODUCT_ID")
BASE_URL = f"https://api.infomaniak.com/2/ai/{PRODUCT_ID}"
HEADERS = {
    "accept": "application/json",
    "Content-Type": "application/json",
    "Authorization": f"Bearer {TOKEN}"
}

# Initialize OpenAI-compatible client for Chat
chat_client = OpenAI(
    base_url=f"{BASE_URL}/openai/v1",
    api_key=TOKEN
)

# Global state for indexed documents
indexed_data = {
    "documents": [],
    "embeddings": [],
    "indexed": False
}


# =============================================================================
# API FUNCTIONS
# =============================================================================

def get_embedding(text: str, mode: str = "index") -> list[float]:
    """Get embedding vector for text using Qwen3-Embedding-8B."""
    response = requests.post(
        f"{BASE_URL}/openai/v1/embeddings",
        headers=HEADERS,
        json={
            "model": "Qwen/Qwen3-Embedding-8B",
            "mode": mode,
            "input": text
        }
    )
    response.raise_for_status()
    return response.json()["data"][0]["embedding"]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Calculate cosine similarity between two vectors."""
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def rerank_documents(query: str, documents: list[str], top_k: int = 3) -> list[dict]:
    """Rerank documents using Qwen3-Reranker."""
    response = requests.post(
        f"{BASE_URL}/cohere/v2/rerank",
        headers=HEADERS,
        json={
            "model": "BAAI/bge-reranker-v2-m3",
            "query": query,
            "documents": documents,
            "top_n": top_k
        }
    )
    response.raise_for_status()
    results = response.json()["results"]
    return [
        {
            "index": r["index"],
            "score": r["relevance_score"],
            "document": documents[r["index"]]
        }
        for r in results
    ]


# =============================================================================
# INDEXING
# =============================================================================

def index_documents_ui(progress=gr.Progress()):
    """Index all documents and return status."""
    documents = get_documents()
    indexed_data["documents"] = documents
    indexed_data["embeddings"] = []

    progress(0, desc="Starting indexing...")

    for i, doc in enumerate(documents):
        emb = get_embedding(doc, mode="index")
        indexed_data["embeddings"].append(emb)
        progress((i + 1) / len(documents), desc=f"Indexing document {i + 1}/{len(documents)}")

    indexed_data["indexed"] = True

    # Create document display
    doc_display = "### Indexed Documents\n\n"
    for i, faq in enumerate(FAQ_DATA):
        doc_display += f"**{i + 1}. {faq['question']}**\n\n"

    return (
        f"✅ Successfully indexed {len(documents)} documents\n"
        f"📐 Embedding dimension: {len(indexed_data['embeddings'][0])}",
        doc_display,
        gr.update(interactive=True),  # Enable query button
        gr.update(interactive=True),  # Enable comparison button
    )


# =============================================================================
# SEARCH & RAG PIPELINE
# =============================================================================

def search_by_embedding(query: str, top_k: int = 5) -> list[tuple[int, float, str]]:
    """Search documents using embedding similarity."""
    query_embedding = get_embedding(query, mode="query")

    scores = []
    for i, doc_emb in enumerate(indexed_data["embeddings"]):
        score = cosine_similarity(query_embedding, doc_emb)
        scores.append((i, score, indexed_data["documents"][i]))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


def format_search_results(results: list[tuple[int, float, str]], title: str = "Results") -> str:
    """Format search results as markdown."""
    output = f"### {title}\n\n"
    for rank, (idx, score, doc) in enumerate(results, 1):
        question = doc.split('\n')[0].replace('Q: ', '')
        output += f"**#{rank}** (score: {score:.4f})\n"
        output += f"> {question}\n\n"
    return output


def format_reranked_results(reranked: list[dict], original_ranks: dict) -> str:
    """Format reranked results showing position changes."""
    output = "### After Reranking\n\n"
    for new_rank, r in enumerate(reranked, 1):
        question = r['document'].split('\n')[0].replace('Q: ', '')
        old_rank = original_ranks.get(r['document'], '?')

        # Show position change
        if old_rank == new_rank:
            change = "→"
        elif old_rank > new_rank:
            change = f"↑ +{old_rank - new_rank}"
        else:
            change = f"↓ -{new_rank - old_rank}"

        output += f"**#{new_rank}** (score: {r['score']:.4f}) {change}\n"
        output += f"> {question}\n\n"
    return output


def run_rag_pipeline(query: str, use_reranker: bool, top_k_embed: int, top_k_final: int):
    """Run the full RAG pipeline with visual output."""
    if not indexed_data["indexed"]:
        yield "❌ Please index documents first!", "", "", ""
        return

    if not query.strip():
        yield "❌ Please enter a query!", "", "", ""
        return

    # Step 1: Embedding Search
    yield "🔍 **Step 1:** Searching with embeddings...", "", "", ""

    candidates = search_by_embedding(query, top_k_embed)
    embed_results = format_search_results(candidates, f"Top {top_k_embed} by Embedding Similarity")

    # Build original rank mapping
    original_ranks = {doc: rank for rank, (_, _, doc) in enumerate(candidates, 1)}

    yield f"✅ **Step 1 complete:** Found {len(candidates)} candidates", embed_results, "", ""

    # Step 2: Reranking (optional)
    if use_reranker:
        yield f"✅ **Step 1 complete**\n\n🎯 **Step 2:** Reranking with cross-attention...", embed_results, "", ""

        candidate_docs = [doc for _, _, doc in candidates]
        reranked = rerank_documents(query, candidate_docs, top_k_final)
        rerank_results = format_reranked_results(reranked, original_ranks)

        context = [r['document'] for r in reranked]

        yield (
            f"✅ **Step 1 complete**\n\n✅ **Step 2 complete:** Reranked to top {top_k_final}\n\n"
            f"💬 **Step 3:** Generating answer with Apertus...",
            embed_results, rerank_results, ""
        )
    else:
        rerank_results = "*Reranker disabled - using embedding results directly*"
        context = [doc for _, _, doc in candidates[:top_k_final]]

        yield (
            f"✅ **Step 1 complete**\n\n⏭️ **Step 2:** Skipped (reranker disabled)\n\n"
            f"💬 **Step 3:** Generating answer with Apertus...",
            embed_results, rerank_results, ""
        )

    # Step 3: Generate Answer
    context_str = "\n\n---\n\n".join(context)

    system_prompt = """You are a helpful Swiss tourism assistant.
Answer questions based on the provided context.
Be concise and friendly. If the context doesn't contain relevant information,
say so and offer general guidance.
Respond in the same language as the user's question."""

    user_prompt = f"""Context from knowledge base:
{context_str}

---

User question: {query}

Please provide a helpful answer based on the context above."""

    response = chat_client.chat.completions.create(
        model="swiss-ai/Apertus-70B-Instruct-2509",
        temperature=0.3,
        stream=True,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    )

    answer = ""
    step_status = (
        f"✅ **Step 1 complete**\n\n"
        f"✅ **Step 2 {'complete' if use_reranker else 'skipped'}**\n\n"
        f"💬 **Step 3:** Generating..."
    )

    for chunk in response:
        if len(chunk.choices) > 0 and chunk.choices[0].delta.content:
            answer += chunk.choices[0].delta.content
            yield step_status, embed_results, rerank_results, answer

    final_status = (
        f"✅ **Step 1 complete:** Embedding search\n\n"
        f"✅ **Step 2 {'complete' if use_reranker else 'skipped'}:** "
        f"{'Reranking' if use_reranker else 'Disabled'}\n\n"
        f"✅ **Step 3 complete:** Answer generated"
    )

    yield final_status, embed_results, rerank_results, answer


# =============================================================================
# COMPARISON MODE
# =============================================================================

def run_comparison(query: str, top_k_embed: int, top_k_final: int):
    """Compare results with and without reranker."""
    if not indexed_data["indexed"]:
        return "❌ Please index documents first!", "", "", "", ""

    if not query.strip():
        return "❌ Please enter a query!", "", "", "", ""

    # Embedding search (same for both)
    candidates = search_by_embedding(query, top_k_embed)
    embed_results = format_search_results(candidates, f"Embedding Search (Top {top_k_embed})")

    # Without reranker
    no_rerank_docs = [doc for _, _, doc in candidates[:top_k_final]]
    no_rerank_display = "### Without Reranker\n\n"
    for i, doc in enumerate(no_rerank_docs, 1):
        question = doc.split('\n')[0].replace('Q: ', '')
        no_rerank_display += f"**#{i}** {question}\n\n"

    # With reranker
    candidate_docs = [doc for _, _, doc in candidates]
    reranked = rerank_documents(query, candidate_docs, top_k_final)

    original_ranks = {doc: rank for rank, (_, _, doc) in enumerate(candidates, 1)}
    with_rerank_display = format_reranked_results(reranked, original_ranks)

    # Analysis
    no_rerank_set = set(no_rerank_docs)
    rerank_set = set(r['document'] for r in reranked)

    analysis = "### Analysis\n\n"
    if no_rerank_set == rerank_set:
        rerank_docs = [r['document'] for r in reranked]
        if no_rerank_docs == rerank_docs:
            analysis += "✅ **No change** - Embedding ranking was already optimal\n"
        else:
            analysis += "🔄 **Same documents, different order** - Reranker reprioritized results\n"
    else:
        added = rerank_set - no_rerank_set
        removed = no_rerank_set - rerank_set
        analysis += "⚡ **Different documents selected!**\n\n"
        if added:
            analysis += "**Promoted by reranker:**\n"
            for doc in added:
                q = doc.split('\n')[0].replace('Q: ', '')
                analysis += f"- {q}\n"
            analysis += "\n"
        if removed:
            analysis += "**Demoted by reranker:**\n"
            for doc in removed:
                q = doc.split('\n')[0].replace('Q: ', '')
                analysis += f"- {q}\n"

    return "✅ Comparison complete", embed_results, no_rerank_display, with_rerank_display, analysis


# =============================================================================
# GRADIO INTERFACE
# =============================================================================

def create_ui():
    """Create the Gradio interface."""

    with gr.Blocks(
        title="Apertus RAG Demo",
        theme=gr.themes.Soft(primary_hue="blue"),
        css="""
        .pipeline-step { padding: 10px; border-radius: 8px; margin: 5px 0; }
        .result-box { min-height: 200px; }
        """
    ) as demo:

        gr.Markdown("""
        # 🇨🇭 Apertus RAG Demo
        ### Infomaniak AI Workshop - Swiss Tourism Assistant

        This demo shows the RAG (Retrieval-Augmented Generation) pipeline using:
        - **Embeddings**: Qwen3-Embedding-8B for semantic search
        - **Reranker**: BAAI/bge-reranker-v2-m3 for precision ranking
        - **Chat**: Apertus-70B-Instruct for answer generation
        """)

        with gr.Tab("📚 Index Documents"):
            gr.Markdown("First, index the Swiss Tourism FAQ documents to create embeddings.")

            index_btn = gr.Button("🚀 Index Documents", variant="primary", size="lg")
            index_status = gr.Textbox(label="Status", lines=2, interactive=False)
            docs_display = gr.Markdown(label="Indexed Documents")

        with gr.Tab("🔍 RAG Query"):
            with gr.Row():
                with gr.Column(scale=1):
                    query_input = gr.Textbox(
                        label="Your Question",
                        placeholder="e.g., How can I visit Switzerland on a budget?",
                        lines=2
                    )

                    with gr.Row():
                        use_reranker = gr.Checkbox(label="Use Reranker", value=True)
                        top_k_embed = gr.Slider(
                            minimum=3, maximum=10, value=5, step=1,
                            label="Embedding candidates"
                        )
                        top_k_final = gr.Slider(
                            minimum=1, maximum=5, value=3, step=1,
                            label="Final context docs"
                        )

                    query_btn = gr.Button("🔎 Search & Generate", variant="primary", interactive=False)

                    gr.Markdown("### Example Queries")
                    gr.Examples(
                        examples=[
                            "How can I visit Switzerland on a budget?",
                            "What can I do in the Swiss Alps during winter?",
                            "Where should I eat traditional Swiss food?",
                            "How do I get to the Matterhorn?",
                            "Is Switzerland safe for tourists?",
                            "Do I need any admin documents?"
                        ],
                        inputs=query_input
                    )

                with gr.Column(scale=1):
                    pipeline_status = gr.Markdown(label="Pipeline Status", value="*Ready to search*")

            with gr.Row():
                with gr.Column():
                    embed_results = gr.Markdown(label="Embedding Results", elem_classes=["result-box"])
                with gr.Column():
                    rerank_results = gr.Markdown(label="Reranked Results", elem_classes=["result-box"])

            gr.Markdown("### 💬 Generated Answer")
            answer_output = gr.Markdown(label="Answer")

        with gr.Tab("⚖️ Reranker Comparison"):
            gr.Markdown("""
            ### Compare With vs Without Reranker
            See how the reranker changes document selection and ordering.
            """)

            with gr.Row():
                compare_query = gr.Textbox(
                    label="Query to Compare",
                    placeholder="e.g., How can I save money in Switzerland?",
                    scale=3
                )
                compare_btn = gr.Button("🔄 Compare", variant="primary", interactive=False)

            compare_status = gr.Markdown()

            with gr.Row():
                with gr.Column():
                    compare_embed = gr.Markdown(label="Step 1: Embedding Search")

            with gr.Row():
                with gr.Column():
                    compare_no_rerank = gr.Markdown(label="Without Reranker")
                with gr.Column():
                    compare_with_rerank = gr.Markdown(label="With Reranker")

            compare_analysis = gr.Markdown(label="Analysis")

        with gr.Tab("ℹ️ About"):
            gr.Markdown("""
            ## How RAG Works

            **RAG (Retrieval-Augmented Generation)** enhances LLM responses by:

            1. **Indexing**: Convert documents to embeddings (dense vectors)
            2. **Retrieval**: Find relevant documents using semantic similarity
            3. **Reranking**: Refine results with cross-attention scoring
            4. **Generation**: Use retrieved context to generate accurate answers

            ### Why Reranking?

            - **Embeddings** (bi-encoder): Fast but approximate matching
            - **Reranker** (cross-encoder): Slower but more precise comparison

            The reranker compares query-document pairs directly, catching nuances
            that embedding similarity might miss.

            ### APIs Used

            | Component | Model | Purpose |
            |-----------|-------|---------|
            | Embeddings | Qwen3-Embedding-8B | Semantic vectors |
            | Reranker | BAAI/bge-reranker-v2-m3 | Precision ranking |
            | Chat | Apertus-70B-Instruct | Answer generation |

            ---
            *Built for Infomaniak AI Workshop - January 2026*
            """)

        # Event handlers
        index_btn.click(
            fn=index_documents_ui,
            outputs=[index_status, docs_display, query_btn, compare_btn]
        )

        query_btn.click(
            fn=run_rag_pipeline,
            inputs=[query_input, use_reranker, top_k_embed, top_k_final],
            outputs=[pipeline_status, embed_results, rerank_results, answer_output]
        )

        compare_btn.click(
            fn=run_comparison,
            inputs=[compare_query, top_k_embed, top_k_final],
            outputs=[compare_status, compare_embed, compare_no_rerank, compare_with_rerank, compare_analysis]
        )

    return demo


if __name__ == "__main__":
    demo = create_ui()
    demo.launch(share=False)