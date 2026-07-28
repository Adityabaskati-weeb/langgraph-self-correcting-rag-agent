import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z_][a-zA-Z0-9_]+", text.lower())


def retrieve_context(
    question: str,
    chunks: list[dict[str, str]],
    top_k: int,
    char_limit: int,
    mode: str,
    embedding_model: str,
    embedding_cache: Path,
) -> tuple[str, str]:
    if mode == "semantic":
        try:
            return retrieve_semantic_context(
                question, chunks, top_k, char_limit, embedding_model, embedding_cache
            )
        except Exception as error:
            print(f"Semantic retrieval unavailable ({error}). Falling back to lexical retrieval.")

    return retrieve_lexical_context(question, chunks, top_k, char_limit), "lexical"


def retrieve_lexical_context(
    question: str,
    chunks: list[dict[str, str]],
    top_k: int,
    char_limit: int,
) -> str:
    query_terms = Counter(tokenize(question))
    if not query_terms:
        return ""

    scored_chunks: list[tuple[float, dict[str, str]]] = []
    query_norm = vector_norm(query_terms.values())

    for chunk in chunks:
        terms = Counter(tokenize(chunk["content"]))
        if not terms:
            continue

        dot = sum(query_terms[token] * terms.get(token, 0) for token in query_terms)
        if dot == 0:
            continue

        chunk_norm = vector_norm(terms.values())
        scored_chunks.append((dot / (query_norm * chunk_norm), chunk))

    scored_chunks.sort(key=lambda item: item[0], reverse=True)
    return format_context(scored_chunks[:top_k] or [(0, chunk) for chunk in chunks[:top_k]], char_limit)


def retrieve_semantic_context(
    question: str,
    chunks: list[dict[str, str]],
    top_k: int,
    char_limit: int,
    embedding_model: str,
    embedding_cache: Path,
) -> tuple[str, str]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(embedding_model)
    chunk_texts = [chunk["content"] for chunk in chunks]
    chunk_embeddings = load_or_build_embeddings(model, chunk_texts, embedding_model, embedding_cache)
    query_embedding = model.encode([question], normalize_embeddings=True)[0].tolist()

    scored = score_semantic_chunks(query_embedding, chunk_embeddings, chunks, top_k)
    return format_context(scored[:top_k], char_limit), "semantic"


def load_or_build_embeddings(
    model,
    texts: list[str],
    model_name: str,
    cache_path: Path,
) -> list[list[float]]:
    fingerprint = hashlib.sha256(
        json.dumps({"model": model_name, "texts": texts}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("fingerprint") == fingerprint:
            print(f"Loading embeddings from cache: {cache_path}")
            return cached["embeddings"]

    print(f"Building embeddings with {model_name}")
    embeddings = model.encode(texts, normalize_embeddings=True).tolist()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"fingerprint": fingerprint, "model": model_name, "embeddings": embeddings}),
        encoding="utf-8",
    )
    return embeddings


def format_context(scored_chunks: list[tuple[float, dict[str, str]]], char_limit: int) -> str:
    context_parts = []
    for score, chunk in scored_chunks:
        context_parts.append(
            f"Source: {chunk['source']}\nRelevance: {score:.3f}\n{chunk['content']}"
        )

    return "\n\n---\n\n".join(context_parts)[:char_limit]


def vector_norm(values: Iterable[int]) -> float:
    return math.sqrt(sum(value * value for value in values)) or 1.0


def dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def score_semantic_chunks(
    query_embedding: list[float],
    chunk_embeddings: list[list[float]],
    chunks: list[dict[str, str]],
    top_k: int,
) -> list[tuple[float, dict[str, str]]]:
    try:
        import faiss
        import numpy as np

        matrix = np.asarray(chunk_embeddings, dtype="float32")
        query = np.asarray([query_embedding], dtype="float32")
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        scores, indexes = index.search(query, min(top_k, len(chunks)))
        return [(float(score), chunks[int(index)]) for score, index in zip(scores[0], indexes[0])]
    except Exception:
        scored = []
        for chunk, embedding in zip(chunks, chunk_embeddings):
            scored.append((dot(query_embedding, embedding), chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored
