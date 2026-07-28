import json
import re
import warnings
from pathlib import Path

warnings.filterwarnings(
    "ignore",
    message="`langchain-community` is being sunset.*",
    category=DeprecationWarning,
)

from bs4 import BeautifulSoup as soup
from langchain_community.document_loaders.recursive_url_loader import RecursiveUrlLoader


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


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
