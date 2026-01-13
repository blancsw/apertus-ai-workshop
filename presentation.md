---
marp: true
theme: default
paginate: true
style: |
  section {
    background-image: linear-gradient(135deg, #ffffff 0%, #eef3f9 100%);
    font-family: 'Inter', 'Segoe UI', Arial, sans-serif;
    color: #2d3748;
  }
  h1 {
    color: #172c4d;
    margin-top: 0.1em;
    margin-bottom: 0.1em;
  }
  h2 {
    color: #00a8ff;
    margin-top: 0;
    margin-bottom: 0.1em; 
  }
  strong {
    color: #00a8ff;
  }
  a {
    color: #00a8ff;
    text-decoration: none;
  }
  code {
    background: #1e293b;
    color: #38bdf8;
    font-family: 'Fira Code', monospace;
    border-radius: 4px;
  }
  pre {
    background: #1e293b;
    color: #e2e8f0;
    border-radius: 8px;
    box-shadow: 0 4px 12px rgba(0, 168, 255, 0.1);
  }
  pre code {
    background: transparent;
    color: inherit;
    padding: 0;
  }
  blockquote {
    border-left: 6px solid #00a8ff;
    background: rgba(0, 168, 255, 0.05);
    color: #4a5568;
    font-style: italic;
    border-radius: 0 8px 8px 0;
  }
  table {
    border-collapse: collapse;
    width: 100%;
  }
  th {
    background: #00a8ff;
    color: white;
    font-weight: bold;
    text-align: left;
    border: 1px solid #00a8ff;
  }
  td {
    border: 1px solid #cbd5e0;
    background: rgba(255,255,255,0.8);
  }
  /* Fix for image layout */
  img[alt~="bg"] {
    object-fit: cover;
  }
---

# Think Apertus is just another LLM?

## Think again.

**Swan Blanc** - AI Research & Development @ Infomaniak

January 13, 2026

---

# Agenda

1. What is Apertus?
2. How it was trained & why open data matters
3. The future of LLMs
4. RAG, Embeddings & Rerankers
5. **Live Demo**
6. Q&A

---

# What is Apertus?

## The Swiss AI Initiative

- **70B parameter** instruction-tuned LLM
- Developed by **Swiss AI** (EPFL, ETH, Swiss universities)
- Trained on **ALPS** supercomputer in Switzerland

> "A European, open-source alternative to closed AI systems"

---

# Apertus at a Glance

| Feature | Details |
|---------|---------|
| Model Size | 70B parameters |
| Architecture | Transformer (Llama-based) |
| Training Data | **Fully open & documented** |
| Languages | Multilingual (EN, DE, FR, IT, ...) |
| API | OpenAI-compatible |
| Hosting | 100% Swiss infrastructure |

---

# Why Open Data Matters

## The Problem with Closed Models

GPT-4, Claude, Gemini: training data = **black box**

| Closed Models | Open Models (Apertus) |
|---------------|----------------------|
| Can't verify data sources | Full transparency |
| No reproducibility | Labs can validate |
| Legal uncertainty | GDPR compliant |
| Trust us | Trust, but verify |

> You can't improve what you can't study.

---

# How Apertus Was Trained

## The 4-Phase Pipeline

| Phase | What | Key Detail                                  |
|-------|------|---------------------------------------------|
| **Pre-training** | 15T tokens | Curriculum learning: basics → math → refinement |
| **Context Extension** | 4k → 65k tokens | Can process entire PDFs/codebases           |
| **SFT** | 3.8M examples | Chat, tool use, multilingual (incl. Romansh!) |
| **Alignment** | quantile-reward-policy-optimization | Scoring LLM answer                          |

---

# The Future of LLMs

## New Architectures at a Glance

- **Mamba/SSM**: Linear complexity - 1M tokens same cost as 10
- **xLSTM/RWKV**: RNNs are back (on steroids)
- **Recursive Models**: Small models (7M) beat giants (Gemini) by *thinking*
  - Hierarchical Reasoning Model
  - Recursive Reasoning with Tiny Networks
- **Titans**: Model learns *during* conversation

> The future isn't bigger, it's smarter.

---

## The Transformer Wall (and how we're breaking it)

| Problem | Impact | Solutions |
|---------|--------|-----------|
| **Quadratic O(N^2)** | Long texts = expensive | SSM (Mamba), xLSTM, RWKV |
| **Memory limits** | Can't process books | Titans (living memory) |
| **No reasoning** | Fast but shallow | System 2 models (TRM) |

---

# Distillation: The Secret Weapon

## How small models get smart

**Old way**: Student learns teacher's *answer*
**New way (2025)**: Student learns teacher's *reasoning process*

```
Teacher: "2+2 = I need to add integers... result is 4"
Student: Learns the THINKING, not just the answer
```

**Result**: 7B models solving problems that needed 100B+

*This is how Apertus Small will outperform giants*

---

# Now Let's Build Something!

## RAG Demo: Swiss Tourism Assistant

Using Infomaniak's AI APIs:

- **Embeddings**: Qwen3-Embedding-8B
- **Reranker**: BAAI/bge-reranker-v2-m3
- **Chat**: Apertus-70B-Instruct

---

# What is RAG?

## Retrieval-Augmented Generation

```
User Question
     |
     v
[1. Retrieve] --> Find relevant documents
     |
     v
[2. Augment]  --> Add context to prompt
     |
     v
[3. Generate] --> LLM produces answer
```

**Why?** LLMs have knowledge cutoffs + can hallucinate

---

# The RAG Pipeline

```python
# 1. User asks a question
query = "How can I visit the Matterhorn?"

# 2. Find relevant documents (embeddings)
candidates = search_by_embedding(query, documents)

# 3. Rerank for precision
best_docs = rerank_documents(query, candidates)

# 4. Generate answer with context
answer = generate_with_apertus(query, best_docs)
```

---

# Understanding Embeddings

## Text as vectors in space

```
"I love pizza"   --> [0.2, -0.5, 0.8, ...]   ─┐
"Pizza is great" --> [0.3, -0.4, 0.7, ...]   ─┴─ Close! Similar meaning
"I hate mondays" --> [-0.6, 0.2, 0.1, ...]   ─── Far! Different meaning
```

**Bi-Encoder**: Embed query and docs separately, compare with cosine similarity
- **Pro**: Super fast (embed once, compare millions)
- **Con**: No direct query-document interaction

---

# The Embeddings Problem

## Sometimes "close" isn't "relevant"

Query: *"budget travel in Switzerland"*

| Doc | Embedding Score | Actually Relevant? |
|-----|-----------------|-------------------|
| "Swiss tourism info" | 0.92 | Maybe |
| "Swiss bank accounts" | 0.88 | No! |
| "Cheap hotels Zurich" | 0.85 | Yes! |

**"Swiss"** matches, but meaning differs! We need something smarter...

---

# Enter: The Reranker

## Cross-Encoder: Score query + doc together

| | Bi-Encoder (Embeddings) | Cross-Encoder (Reranker) |
|---|---|---|
| Speed | Fast | Slower |
| Accuracy | Good | **Better** |
| Scale | Millions of docs | Top-k only |
| Use case | Initial retrieval | Final ranking |

```
Query: "budget travel"  +  Doc: "Switzerland is expensive, but save..."
       └────────────────────────────────────────────────────────────┘
                    Reranker sees BOTH → relevance = 0.94
```

**Best practice**: Embeddings first (fast, broad) → Rerank top results (accurate)

---

# The Full Pipeline

```
User: "How can I visit Switzerland on a budget?"
           |
           v
    [Embedding Search]
    Find top 5 candidates (fast, broad)
           |
           v
    [Reranker]
    Re-score top 5, pick best 3 (accurate)
           |
           v
    [Apertus]
    Generate answer with context
```

---

# Demo Time!

## Let's see RAG in action

```bash
python rag_demo_gradio.py

```

| Endpoint | Model | Purpose |
|----------|-------|---------|
| `/openai/v1/embeddings` | Qwen3-Embedding-8B | Text to vectors |
| `/cohere/v2/rerank` | BAAI/bge-reranker-v2-m3 | Re-score relevance |
| `/openai/v1/chat/completions` | Apertus-70B | Generate text |

All **OpenAI-compatible**!

---

# Getting Started with Infomaniak AI

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://api.infomaniak.com/2/ai/{product}/openai/v1",
    api_key="your_token"
)
response = client.chat.completions.create(
    model="swiss-ai/Apertus-70B-Instruct-2509",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

**Why Infomaniak?** Swiss hosting, no data retention, GDPR compliant, competitive pricing

---

# Key Takeaways

1. **Apertus**: Open, Swiss, transparent LLM
2. **Open data** enables research, distillation & trust
3. **New architectures** are coming (SSM, Mamba, reasoning models)
4. **RAG** = Retrieve + Augment + Generate
5. **Embeddings** for speed, **Rerankers** for precision

**Resources**: [developer.infomaniak.com](https://developer.infomaniak.com/) | Demo code available after session

---

# Q&A

## Questions?

**Swan Blanc**
AI Research & Development @ Infomaniak

Let's discuss!

---

# Thank You!