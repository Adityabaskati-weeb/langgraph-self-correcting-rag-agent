# LangGraph: Self-Correcting RAG Agent for Code Generation

This project is a LangGraph-based RAG agent that generates Python scripts for Hugging Face Diffusers tasks, validates the generated code, and retries when validation fails.

The agent now uses a retrieval flow instead of stuffing all documentation into the prompt:

```text
User question -> Load or cache docs -> Chunk docs -> Retrieve relevant chunks -> Generate code -> Validate code -> Retry on failure
```

## Features

- Loads Hugging Face Diffusers documentation and caches it locally.
- Retrieves only the most relevant documentation chunks for the user request.
- Uses Gemini through LangChain, with the model configurable by environment variable.
- Parses model output into structured `description`, `code`, and `explanation` fields.
- Validates generated code without using unsafe in-process `exec()`.
- Supports CLI questions instead of a hard-coded prompt.
- Provides cleaner messages for quota and API-key failures.

## Files

- `rag_agent.py` - Main LangGraph workflow and RAG agent.
- `requirements.txt` - Python dependencies.
- `.env.example` - Environment variable template.
- `.gitignore` - Common Python, cache, and environment files to exclude from Git.

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
pip install -r requirements.txt
```

Create a `.env` file:

```bash
cp .env.example .env
```

Add your Gemini API key to `.env`:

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

Refresh the documentation cache:

```bash
python rag_agent.py --refresh-cache "generate a text-to-image script with a fixed seed"
```

## Configuration

All settings can be changed in `.env` or in the shell.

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
| `RAG_MAX_ITERATIONS` | `5` | Maximum generate-check retry loop count. |
| `RAG_CODE_CHECK_MODE` | `syntax` | `syntax`, `subprocess`, or `none`. |
| `RAG_CODE_TIMEOUT` | `20` | Subprocess validation timeout in seconds. |
| `RAG_REFLECT` | `false` | Use a reflection step before retrying. |

PowerShell example:

```powershell
$env:GOOGLE_MODEL="gemini-2.5-flash"
$env:RAG_CONTEXT_CHAR_LIMIT="8000"
python rag_agent.py "generate an image-to-image diffusers script"
```

## Code Validation

The default mode is:

```env
RAG_CODE_CHECK_MODE=syntax
```

This parses generated code with Python's AST parser and blocks a small set of dangerous operations. It does not run generated Diffusers scripts, which avoids accidental model downloads, GPU usage, or file writes during validation.

For stronger validation, use subprocess mode:

```powershell
$env:RAG_CODE_CHECK_MODE="subprocess"
python rag_agent.py "generate a script"
```

Subprocess mode writes generated code to a temporary file, runs it with a timeout, and captures stdout/stderr. Use it carefully because generated scripts may download models or require large compute resources.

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

`langchain-community` deprecation warning:

The current loader still works, but LangChain has announced migration away from `langchain-community`. This project keeps it for the recursive URL loader until a direct replacement is adopted.
