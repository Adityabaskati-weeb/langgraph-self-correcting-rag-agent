import argparse
import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import warnings
from collections import Counter
from pathlib import Path
from typing import Annotated, Sequence, TypedDict

warnings.filterwarnings(
    "ignore",
    message="`langchain-community` is being sunset.*",
    category=DeprecationWarning,
)

from bs4 import BeautifulSoup as soup
from dotenv import load_dotenv
from langchain_community.document_loaders.recursive_url_loader import RecursiveUrlLoader
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_google_genai import GoogleGenerativeAI
from langgraph.graph import END, START, StateGraph, add_messages
from pydantic import BaseModel


load_dotenv()

DEFAULT_DOC_URL = "https://huggingface.co/docs/diffusers/stable_diffusion"
DEFAULT_QUESTION = "generate image of an old man in 20 inference steps"
DEFAULT_CACHE_PATH = Path(".cache") / "diffusers_docs.json"
BLOCKED_CODE_PATTERNS = (
    r"\bos\.system\s*\(",
    r"\bsubprocess\.",
    r"\bshutil\.rmtree\s*\(",
    r"\bPath\s*\([^)]*\)\.unlink\s*\(",
    r"\bopen\s*\([^)]*['\"]w",
    r"\beval\s*\(",
    r"\bexec\s*\(",
)


class DiffuserCodeOutput(BaseModel):
    description: str
    code: str
    explanation: str


class AgentState(TypedDict):
    error: str
    messages: Annotated[Sequence[BaseMessage], add_messages]
    output: str
    description: str
    explanation: str
    iterations: int


def env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {value!r}")


def load_docs(url: str, max_depth: int, cache_path: Path, refresh_cache: bool) -> list[dict[str, str]]:
    if cache_path.exists() and not refresh_cache:
        print(f"Loading documentation from cache: {cache_path}")
        return json.loads(cache_path.read_text(encoding="utf-8"))

    print(f"Loading documentation from {url} with max depth {max_depth}")
    loader = RecursiveUrlLoader(
        url=url,
        max_depth=max_depth,
        extractor=lambda x: soup(x, "html.parser").text,
    )
    loaded_docs = loader.load()
    docs = [
        {
            "source": doc.metadata.get("source", url),
            "content": normalize_text(doc.page_content),
        }
        for doc in loaded_docs
    ]
    docs = sorted(docs, key=lambda doc: doc["source"])

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(docs, indent=2), encoding="utf-8")
    print(f"Cached {len(docs)} documentation pages at {cache_path}")
    return docs


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_docs(docs: list[dict[str, str]], chunk_size: int, overlap: int) -> list[dict[str, str]]:
    chunks: list[dict[str, str]] = []
    step = max(1, chunk_size - overlap)

    for doc in docs:
        content = doc["content"]
        for start in range(0, len(content), step):
            chunk = content[start : start + chunk_size].strip()
            if len(chunk) < 120:
                continue
            chunks.append({"source": doc["source"], "content": chunk})

    return chunks


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z_][a-zA-Z0-9_]+", text.lower())


def retrieve_context(question: str, chunks: list[dict[str, str]], top_k: int, char_limit: int) -> str:
    query_terms = Counter(tokenize(question))
    if not query_terms:
        return ""

    scored_chunks: list[tuple[float, dict[str, str]]] = []
    for chunk in chunks:
        terms = Counter(tokenize(chunk["content"]))
        if not terms:
            continue

        dot = sum(query_terms[token] * terms.get(token, 0) for token in query_terms)
        if dot == 0:
            continue

        query_norm = math.sqrt(sum(value * value for value in query_terms.values()))
        chunk_norm = math.sqrt(sum(value * value for value in terms.values()))
        scored_chunks.append((dot / (query_norm * chunk_norm), chunk))

    scored_chunks.sort(key=lambda item: item[0], reverse=True)
    selected = scored_chunks[:top_k] or [(0, chunk) for chunk in chunks[:top_k]]

    context_parts = []
    for score, chunk in selected:
        context_parts.append(
            f"Source: {chunk['source']}\nRelevance: {score:.3f}\n{chunk['content']}"
        )

    context = "\n\n---\n\n".join(context_parts)
    return context[:char_limit]


def build_system_message(context: str, parser: PydanticOutputParser) -> SystemMessage:
    return SystemMessage(
        content=f"""<instructions>
You are an expert coding assistant specializing in the Hugging Face `diffusers` library.
Your task is to answer the user's question by generating a complete, executable Python script.

Use only the relevant documentation excerpts below. If the excerpts are insufficient, make a conservative implementation and explain the assumption.

Relevant `diffusers` documentation:
-------
{context}
-------

You must respond in JSON with the following fields:
{parser.get_format_instructions()}

Strictly follow this structure:
1. `description`: A one-line summary of what the script does.
2. `code`: A full working Python script with no markdown formatting.
3. `explanation`: A short paragraph explaining key parameters and decisions.
</instructions>"""
    )


def validate_generated_code(code: str, mode: str, timeout_seconds: int) -> tuple[bool, str]:
    blocked = [pattern for pattern in BLOCKED_CODE_PATTERNS if re.search(pattern, code)]
    if blocked:
        return False, "Generated code contains blocked operations: " + ", ".join(blocked)

    try:
        ast.parse(code)
    except SyntaxError as error:
        return False, f"Syntax error: {error}"

    if mode == "none":
        return True, "Skipped execution check after syntax validation."

    if mode == "syntax":
        return True, "Syntax validation passed."

    if mode != "subprocess":
        return False, f"Unsupported RAG_CODE_CHECK_MODE={mode!r}. Use syntax, subprocess, or none."

    with tempfile.TemporaryDirectory(prefix="rag_agent_") as temp_dir:
        script_path = Path(temp_dir) / "generated_solution.py"
        script_path.write_text(code, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=temp_dir,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )

    output = "\n".join(part for part in (result.stdout, result.stderr) if part).strip()
    if result.returncode == 0:
        return True, output or "Subprocess execution completed successfully."

    return False, output or f"Subprocess exited with code {result.returncode}."


def build_agent(
    llm: GoogleGenerativeAI,
    parser: PydanticOutputParser,
    code_check_mode: str,
    code_timeout: int,
    max_iterations: int,
    reflect_on_error: bool,
):
    def generate(state: AgentState) -> AgentState:
        print("Generating code solution")

        messages = list(state["messages"])
        iterations = state["iterations"]

        if state["error"] == "yes":
            messages.append(HumanMessage(content="Try again. Fix the code and follow the structure."))

        response_text = llm.invoke(messages)
        parsed = parser.parse(response_text)

        messages.append(AIMessage(content=response_text))
        iterations += 1

        return {
            "output": parsed.code,
            "description": parsed.description,
            "explanation": parsed.explanation,
            "iterations": iterations,
            "messages": messages,
            "error": "",
        }

    def code_check(state: AgentState) -> AgentState:
        print(f"Checking generated code with mode: {code_check_mode}")

        messages = list(state["messages"])
        success, result = validate_generated_code(
            state["output"],
            mode=code_check_mode,
            timeout_seconds=code_timeout,
        )

        if not success:
            print("Code validation failed:", result)
            messages.append(HumanMessage(content=f"Your solution failed validation:\n{result}"))
            return {
                "output": state["output"],
                "description": state["description"],
                "explanation": state["explanation"],
                "messages": messages,
                "iterations": state["iterations"],
                "error": "yes",
            }

        print("Code validation passed")
        return {
            "output": state["output"],
            "description": state["description"],
            "explanation": state["explanation"],
            "messages": messages,
            "iterations": state["iterations"],
            "error": "no",
        }

    def reflect(state: AgentState) -> AgentState:
        print("Reflecting on the error")

        messages = list(state["messages"])
        messages.append(HumanMessage(content="Reflect on the validation error and explain how to fix it."))
        reflection = llm.invoke(messages)
        messages.append(AIMessage(content=reflection))

        return {
            "output": state["output"],
            "description": state["description"],
            "explanation": state["explanation"],
            "messages": messages,
            "iterations": state["iterations"],
            "error": state["error"],
        }

    def should_continue(state: AgentState) -> str:
        if state["error"] == "no" or state["iterations"] >= max_iterations:
            print("Decision: Finish")
            return "end"

        print("Decision: Retry solution")
        return "reflect" if reflect_on_error else "generate"

    workflow = StateGraph(AgentState)
    workflow.add_node("generate", generate)
    workflow.add_node("check_code", code_check)
    workflow.add_node("reflect", reflect)
    workflow.add_edge(START, "generate")
    workflow.add_edge("generate", "check_code")
    workflow.add_conditional_edges(
        "check_code",
        should_continue,
        {"end": END, "reflect": "reflect", "generate": "generate"},
    )
    workflow.add_edge("reflect", "generate")

    return workflow.compile()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a self-correcting LangGraph RAG agent for Diffusers code generation."
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="Code-generation request. Defaults to a Stable Diffusion example.",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Reload documentation from the web instead of using the local cache.",
    )
    return parser.parse_args()


def print_runtime_error(error: Exception) -> None:
    message = str(error)
    if "RESOURCE_EXHAUSTED" in message or "429" in message:
        print(
            "\nGemini quota was exceeded. Try a lighter model or reduce prompt size:\n"
            "  $env:GOOGLE_MODEL=\"gemini-2.5-flash\"\n"
            "  $env:RAG_CONTEXT_CHAR_LIMIT=\"6000\"\n"
            "  python rag_agent.py \"your request\"\n",
            file=sys.stderr,
        )
        return

    if "API key" in message or "GOOGLE_API_KEY" in message or "GEMINI_API_KEY" in message:
        print(
            "\nMissing or invalid Gemini API key. Set GOOGLE_API_KEY in your shell or .env file.",
            file=sys.stderr,
        )
        return

    print(f"\nAgent failed: {message}", file=sys.stderr)


def main() -> int:
    args = parse_args()
    question = " ".join(args.question).strip() or os.getenv("RAG_QUESTION", DEFAULT_QUESTION)

    doc_url = os.getenv("RAG_DOC_URL", DEFAULT_DOC_URL)
    doc_max_depth = env_int("RAG_DOC_MAX_DEPTH", 2)
    chunk_size = env_int("RAG_CHUNK_SIZE", 1600)
    chunk_overlap = env_int("RAG_CHUNK_OVERLAP", 200)
    top_k = env_int("RAG_TOP_K", 5)
    context_char_limit = env_int("RAG_CONTEXT_CHAR_LIMIT", 12000)
    max_iterations = env_int("RAG_MAX_ITERATIONS", 5)
    code_timeout = env_int("RAG_CODE_TIMEOUT", 20)
    cache_path = Path(os.getenv("RAG_DOC_CACHE", str(DEFAULT_CACHE_PATH)))
    code_check_mode = os.getenv("RAG_CODE_CHECK_MODE", "syntax").lower()
    reflect_on_error = os.getenv("RAG_REFLECT", "false").lower() in {"1", "true", "yes"}
    model_name = os.getenv("GOOGLE_MODEL", "gemini-2.5-flash")

    try:
        docs = load_docs(doc_url, doc_max_depth, cache_path, args.refresh_cache)
        chunks = chunk_docs(docs, chunk_size, chunk_overlap)
        context = retrieve_context(question, chunks, top_k, context_char_limit)
        print(
            f"Retrieved {min(top_k, len(chunks))} of {len(chunks)} chunks "
            f"for a {len(context)} character prompt context"
        )
        print(f"Using Gemini model: {model_name}")

        output_parser = PydanticOutputParser(pydantic_object=DiffuserCodeOutput)
        llm = GoogleGenerativeAI(model=model_name, temperature=0)
        app = build_agent(
            llm=llm,
            parser=output_parser,
            code_check_mode=code_check_mode,
            code_timeout=code_timeout,
            max_iterations=max_iterations,
            reflect_on_error=reflect_on_error,
        )

        initial_state = {
            "messages": [
                build_system_message(context, output_parser),
                HumanMessage(content=question),
            ],
            "iterations": 0,
            "error": "",
            "output": "",
            "description": "",
            "explanation": "",
        }

        solution = app.invoke(initial_state)
    except KeyboardInterrupt:
        print("\nStopped by user.", file=sys.stderr)
        return 130
    except Exception as error:
        print_runtime_error(error)
        return 1

    print("\n--- FINAL RESULT ---")
    print("Description:\n", solution["description"])
    print("\nCode:\n", solution["output"])
    print("\nExplanation:\n", solution["explanation"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
