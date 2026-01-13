# Apertus AI Workshop

A hands-on workshop demonstrating RAG (Retrieval-Augmented Generation) using Infomaniak's Apertus AI APIs.

## Features

- **Chat API**: Swiss-made Apertus-70B LLM with multilingual support (DE/FR/IT/EN)
- **Embeddings API**: Qwen3-Embedding-8B for semantic search
- **Reranker API**: BAAI/bge-reranker-v2-m3 for precision ranking
- **Interactive RAG Demo**: Gradio-based UI showcasing the full pipeline

## Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (fast Python package manager)
- Infomaniak AI API credentials (TOKEN and PRODUCT_ID)

## Installation

1. Install uv (if not already installed):
   ```bash
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

   # macOS/Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Clone the repository:
   ```bash
   git clone <repository-url>
   cd ai-workshop
   ```

3. Install python
   ```bash
   uv python install 3.13
   ```

## Configuration

> Follow this FAQ to creat your AI service API product & api key: https://faq.infomaniak.com/2845

1. Copy the example environment file:
   ```bash
   cp example.env .env
   ```

2. Edit `.env` and add your Infomaniak credentials:
   ```
   TOKEN=your_api_token_here
   PRODUCT_ID=your_product_id_here
   ```

## Usage

### API Tutorial (`api_tutorial.py`)

Step-by-step demonstration of each Infomaniak AI API individually.

```bash
# Run specific steps
uv run python api_tutorial.py 1    # Chat API (Apertus-70B)
uv run python api_tutorial.py 2    # Embeddings API (Qwen3-Embedding)
uv run python api_tutorial.py 3    # Reranker API (bge-reranker-v2-m3)
uv run python api_tutorial.py 4    # Full RAG pipeline overview

# Run all steps interactively
uv run python api_tutorial.py
```

**Steps covered:**
1. **Chat API** - Simple completions and streaming with Apertus-70B
2. **Embeddings API** - Text vectorization with index/query modes
3. **Reranker API** - Cross-attention document ranking
4. **Full Pipeline** - Overview of combining all APIs

### RAG Demo with Gradio (`rag_demo_gradio.py`)

Interactive web interface demonstrating a complete RAG pipeline on Swiss tourism FAQs.

```bash
uv run python rag_demo_gradio.py
```

Then open your browser to the URL shown (typically `http://127.0.0.1:7860`).

**Features:**
- **Index Documents**: Embed the Swiss Tourism FAQ knowledge base
- **RAG Query**: Ask questions and see the full pipeline in action
  - Embedding search with similarity scores
  - Optional reranking with cross-attention
  - Answer generation with Apertus-70B
- **Reranker Comparison**: Side-by-side comparison with/without reranker

**Example queries:**
- "How can I visit Switzerland on a budget?"
- "What can I do in the Swiss Alps during winter?"
- "How do I get to the Matterhorn?"

### Marp Presentations

This project includes Marp-powered presentations for workshop slides.

#### Setup

Install the Marp CLI:
```bash
# Using npm
npm install -g @marp-team/marp-cli

# Or using uv with npx (no install needed)
npx @marp-team/marp-cli --version
```

Alternatively, install the [Marp for VS Code](https://marketplace.visualstudio.com/items?itemName=marp-team.marp-vscode) extension for live preview.

#### Usage

```bash
# Preview in browser (live reload)
npx @marp-team/marp-cli -p presentation.md

# Export to HTML
npx @marp-team/marp-cli presentation.md -o presentation.html

# Export to PDF
npx @marp-team/marp-cli presentation.md --pdf -o presentation.pdf

# Export to PowerPoint
npx @marp-team/marp-cli presentation.md --pptx -o presentation.pptx
```

## API Models Used

| Component   | Model                        | Purpose              |
|-------------|------------------------------|----------------------|
| Chat        | swiss-ai/Apertus-70B-Instruct-2509 | Answer generation    |
| Embeddings  | Qwen/Qwen3-Embedding-8B      | Semantic vectors     |
| Reranker    | BAAI/bge-reranker-v2-m3      | Precision ranking    |

## Project Structure

```
ai-workshop/
├── api_tutorial.py      # Step-by-step API tutorial
├── rag_demo_gradio.py   # Interactive Gradio RAG demo
├── swiss_faq.py         # Sample FAQ knowledge base
├── presentation.md      # Marp presentation slides
├── example.env          # Environment template
├── .env                 # Your credentials (not committed)
└── README.md            # This file
```

## License

Workshop materials by Swan Blanc, Infomaniak.