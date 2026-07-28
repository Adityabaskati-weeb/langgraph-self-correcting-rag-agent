import argparse
import sys

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_google_genai import GoogleGenerativeAI

from rag_agent_lib.config import DEFAULT_QUESTION, Settings
from rag_agent_lib.docs import chunk_docs, load_docs
from rag_agent_lib.output import save_solution
from rag_agent_lib.retrieval import retrieve_context
from rag_agent_lib.workflow import DiffuserCodeOutput, build_agent, build_system_message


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
    parser.add_argument("--model", help="Gemini model name. Overrides GOOGLE_MODEL.")
    parser.add_argument("--top-k", type=int, help="Number of retrieved chunks.")
    parser.add_argument("--check-mode", choices=["syntax", "subprocess", "none"], help="Code validation mode.")
    parser.add_argument("--retrieval-mode", choices=["semantic", "lexical"], help="Retrieval strategy.")
    parser.add_argument("--no-save", action="store_true", help="Do not save generated code to disk.")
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
    load_dotenv()
    args = parse_args()
    settings = Settings.from_env()

    question = " ".join(args.question).strip() or DEFAULT_QUESTION
    model_name = args.model or settings.model_name
    top_k = args.top_k or settings.top_k
    code_check_mode = args.check_mode or settings.code_check_mode
    retrieval_mode = args.retrieval_mode or settings.retrieval_mode
    save_enabled = settings.save_output and not args.no_save

    try:
        docs = load_docs(settings.doc_url, settings.doc_max_depth, settings.doc_cache, args.refresh_cache)
        chunks = chunk_docs(docs, settings.chunk_size, settings.chunk_overlap)
        context, actual_retrieval_mode = retrieve_context(
            question=question,
            chunks=chunks,
            top_k=top_k,
            char_limit=settings.context_char_limit,
            mode=retrieval_mode,
            embedding_model=settings.embedding_model,
            embedding_cache=settings.embedding_cache,
        )
        print(
            f"Retrieved {min(top_k, len(chunks))} of {len(chunks)} chunks "
            f"with {actual_retrieval_mode} retrieval for a {len(context)} character prompt context"
        )
        print(f"Using Gemini model: {model_name}")

        output_parser = PydanticOutputParser(pydantic_object=DiffuserCodeOutput)
        llm = GoogleGenerativeAI(model=model_name, temperature=0)
        app = build_agent(
            llm=llm,
            parser=output_parser,
            code_check_mode=code_check_mode,
            code_timeout=settings.code_timeout,
            max_iterations=settings.max_iterations,
            reflect_on_error=settings.reflect_on_error,
        )

        solution = app.invoke(
            {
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
        )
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

    if save_enabled:
        script_path, metadata_path = save_solution(solution, settings.output_dir, question)
        print(f"\nSaved code: {script_path}")
        print(f"Saved metadata: {metadata_path}")

    return 0
