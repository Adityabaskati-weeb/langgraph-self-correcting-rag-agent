# LangGraph: Self-Correcting RAG Agent for Code Generation

This project is a LangGraph-based RAG agent that generates Python scripts for Hugging Face Diffusers tasks, validates the generated code, saves the result, and retries when validation fails.

```text
User question
  -> load/cache docs
  -> chunk docs
  -> retrieve relevant chunks with semantic embeddings or lexical fallback
  -> generate code with Gemini
  -> validate generated code
  -> retry on failure
  -> save generated script and metadata
```

## Features

- LangGraph generate-check-retry workflow.
- Hugging Face Diffusers documentation loading with local cache.
- Semantic retrieval with `sentence-transformers` and optional FAISS acceleration.
- Lexical retrieval fallback when semantic dependencies are not installed.
- Gemini model selection through CLI or environment variables.
- Structured output parsing with Pydantic.
- Safer generated-code validation without in-process `exec()`.
- Optional subprocess validation with timeout.
- CLI prompt support.
- Generated code and metadata saved to `generated_outputs/`.
- Unit tests and GitHub Actions CI.

## Project Layout

```text
rag_agent.py                 # CLI entrypoint
rag_agent_lib/
  cli.py                     # command-line orchestration
  config.py                  # environment-backed settings
  docs.py                    # docs loading, caching, chunking
  retrieval.py               # semantic/lexical retrieval
  validation.py              # generated-code validation
  workflow.py                # LangGraph workflow
  output.py                  # saved generated scripts and metadata
tests/                       # unit tests
examples/sample_output.md    # sample run transcript
.github/workflows/ci.yml     # GitHub Actions CI
```

## Setup

Create and activate a virtual environment, then install base dependencies:

```bash
python -m venv .venv
pip install -r requirements.txt
```

For semantic retrieval with embeddings and FAISS:

```bash
pip install -r requirements-semantic.txt
```

Create a `.env` file:

```bash
cp .env.example .env
```

Add your Gemini API key:

```env
GOOGLE_API_KEY=your_api_key_here
GOOGLE_MODEL=gemini-2.5-flash
```

Do not commit `.env`.

## Run

Use the default prompt:

```bash
python rag_agent.py
```

Pass your own prompt:

```bash
python rag_agent.py "generate a Stable Diffusion script that creates a cyberpunk city image in 20 inference steps"
```

Use CLI overrides:

```bash
python rag_agent.py \
  --model gemini-2.5-flash \
  --retrieval-mode semantic \
  --top-k 5 \
  --check-mode syntax \
  "generate a text-to-image script with a fixed seed"
```

Refresh the documentation cache:

```bash
python rag_agent.py --refresh-cache "generate an image-to-image diffusers script"
```

Skip saving generated output:

```bash
python rag_agent.py --no-save "generate a script"
```

## Configuration

All settings can be changed in `.env`, in the shell, or with supported CLI flags.

| Variable | Default | Purpose |
| --- | --- | --- |
| `GOOGLE_API_KEY` | empty | Gemini API key. |
| `GOOGLE_MODEL` | `gemini-2.5-flash` | Gemini model to call. |
| `RAG_DOC_URL` | Diffusers Stable Diffusion docs | Documentation root URL. |
| `RAG_DOC_MAX_DEPTH` | `2` | Recursive documentation crawl depth. |
| `RAG_DOC_CACHE` | `.cache/diffusers_docs.json` | Local docs cache path. |
| `RAG_CHUNK_SIZE` | `1600` | Character size for each docs chunk. |
| `RAG_CHUNK_OVERLAP` | `200` | Character overlap between chunks. |
| `RAG_TOP_K` | `5` | Number of chunks retrieved for each question. |
| `RAG_CONTEXT_CHAR_LIMIT` | `12000` | Maximum retrieved context sent to the model. |
| `RAG_RETRIEVAL_MODE` | `semantic` | `semantic` or `lexical`. |
| `RAG_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model for semantic retrieval. |
| `RAG_EMBEDDING_CACHE` | `.cache/doc_embeddings.json` | Embedding cache path. |
| `RAG_MAX_ITERATIONS` | `5` | Maximum generate-check retry loop count. |
| `RAG_CODE_CHECK_MODE` | `syntax` | `syntax`, `subprocess`, or `none`. |
| `RAG_CODE_TIMEOUT` | `20` | Subprocess validation timeout in seconds. |
| `RAG_REFLECT` | `false` | Use a reflection step before retrying. |
| `RAG_OUTPUT_DIR` | `generated_outputs` | Directory for generated scripts and metadata. |
| `RAG_SAVE_OUTPUT` | `true` | Save generated output files. |

PowerShell example:

```powershell
$env:GOOGLE_MODEL="gemini-2.5-flash"
$env:RAG_CONTEXT_CHAR_LIMIT="8000"
python rag_agent.py "generate an image-to-image diffusers script"
```

## Code Validation

Default:

```env
RAG_CODE_CHECK_MODE=syntax
```

This parses generated code with Python's AST parser and blocks a small set of dangerous operations. It does not run generated Diffusers scripts, avoiding accidental model downloads, GPU usage, or file writes during validation.

For stronger validation:

```powershell
$env:RAG_CODE_CHECK_MODE="subprocess"
python rag_agent.py "generate a script"
```

Subprocess mode writes generated code to a temporary file, runs it with a timeout, and captures stdout/stderr. Use it carefully because generated scripts may download models or require large compute resources.

## Tests

Run the test suite:

```bash
python -m unittest discover -s tests
```

Compile check:

```bash
python -m py_compile rag_agent.py rag_agent_lib/*.py
```

GitHub Actions runs compile checks and tests on every push and pull request.

## Troubleshooting

`RESOURCE_EXHAUSTED` or `429`:

Your Gemini quota was exceeded. Try a lighter model or smaller prompt:

```powershell
$env:GOOGLE_MODEL="gemini-2.5-flash"
$env:RAG_CONTEXT_CHAR_LIMIT="6000"
python rag_agent.py "your request"
```

Missing API key:

Set `GOOGLE_API_KEY` in `.env` or in your shell.

Slow first run:

The first run crawls documentation and writes `.cache/diffusers_docs.json`. Later runs use the cache. Use `--refresh-cache` only when you want fresh docs.

Semantic retrieval falls back to lexical:

Install the optional semantic dependencies:

```bash
pip install -r requirements-semantic.txt
```
