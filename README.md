# LangGraph: Self-Correcting RAG Agent for Code Generation

This project contains a LangGraph-based self-correcting RAG agent that generates Python code using documentation from Hugging Face Diffusers.

The agent:

- Loads and preprocesses Diffusers documentation.
- Uses a Gemini model through LangChain.
- Generates structured code output with Pydantic parsing.
- Executes the generated code to validate it.
- Retries generation when execution fails.

## Files

- `rag_agent.py` - Main LangGraph workflow and code-generation agent.
- `requirements.txt` - Python dependencies.
- `.gitignore` - Common Python and environment files to exclude from Git.

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
pip install -r requirements.txt
```

Create a `.env` file with your Google API key:

```bash
GOOGLE_API_KEY=your_api_key_here
```

## Run

```bash
python rag_agent.py
```

The default prompt in `rag_agent.py` asks the agent to generate a Stable Diffusion image script.
