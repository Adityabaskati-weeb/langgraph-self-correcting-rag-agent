import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_DOC_URL = "https://huggingface.co/docs/diffusers/stable_diffusion"
DEFAULT_QUESTION = "generate image of an old man in 20 inference steps"
DEFAULT_CACHE_PATH = Path(".cache") / "diffusers_docs.json"


def env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {value!r}")


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    doc_url: str
    doc_max_depth: int
    doc_cache: Path
    chunk_size: int
    chunk_overlap: int
    top_k: int
    context_char_limit: int
    max_iterations: int
    code_timeout: int
    code_check_mode: str
    reflect_on_error: bool
    model_name: str
    retrieval_mode: str
    embedding_model: str
    embedding_cache: Path
    output_dir: Path
    save_output: bool

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            doc_url=os.getenv("RAG_DOC_URL", DEFAULT_DOC_URL),
            doc_max_depth=env_int("RAG_DOC_MAX_DEPTH", 2),
            doc_cache=Path(os.getenv("RAG_DOC_CACHE", str(DEFAULT_CACHE_PATH))),
            chunk_size=env_int("RAG_CHUNK_SIZE", 1600),
            chunk_overlap=env_int("RAG_CHUNK_OVERLAP", 200),
            top_k=env_int("RAG_TOP_K", 5),
            context_char_limit=env_int("RAG_CONTEXT_CHAR_LIMIT", 12000),
            max_iterations=env_int("RAG_MAX_ITERATIONS", 5),
            code_timeout=env_int("RAG_CODE_TIMEOUT", 20),
            code_check_mode=os.getenv("RAG_CODE_CHECK_MODE", "syntax").lower(),
            reflect_on_error=env_bool("RAG_REFLECT", False),
            model_name=os.getenv("GOOGLE_MODEL", "gemini-2.5-flash"),
            retrieval_mode=os.getenv("RAG_RETRIEVAL_MODE", "semantic").lower(),
            embedding_model=os.getenv("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
            embedding_cache=Path(os.getenv("RAG_EMBEDDING_CACHE", ".cache/doc_embeddings.json")),
            output_dir=Path(os.getenv("RAG_OUTPUT_DIR", "generated_outputs")),
            save_output=env_bool("RAG_SAVE_OUTPUT", True),
        )
