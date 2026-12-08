"""Lexical scoring and rank fusion for knowledge chunks."""

import heapq
import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from typing import Any, Iterable


RECALL_K = 20
RERANK_LIMIT = 12
_TERMS = re.compile(r"[a-z0-9]+(?:[-_.:/][a-z0-9]+)*|[\u3400-\u9fff]+")
_PARTS = re.compile(r"[-_.:/]+")


@lru_cache(maxsize=4096)
def _terms(text: str) -> tuple[str, ...]:
    tokens = []
    for match in _TERMS.findall(unicodedata.normalize("NFKC", text).casefold()):
        if match[0].isascii():
            tokens.append(match)
            tokens.extend(part for part in _PARTS.split(match) if part != match)
        else:
            tokens.extend(match)
            tokens.extend(match[index:index + 2] for index in range(len(match) - 1))
    return tuple(tokens)


def bm25_rank(query: str, chunks: Iterable[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    query_terms = frozenset(_terms(query))
    if not query_terms:
        return []

    size = total_length = 0
    frequencies: Counter[str] = Counter()
    matching = []
    for chunk in chunks:
        tokens = _terms(f"{chunk['title'][:256]} {chunk['section_path'][-256:]} {chunk['content']}")
        if not tokens:
            continue
        counts = Counter(token for token in tokens if token in query_terms)
        size += 1
        total_length += len(tokens)
        if counts:
            frequencies.update(counts.keys())
            matching.append((chunk, len(tokens), counts))
    if not matching:
        return []

    average_length = total_length / size
    idf = {term: math.log1p((size - count + 0.5) / (count + 0.5))
           for term, count in frequencies.items()}
    k1, b = 1.5, 0.75
    ranked = []
    for chunk, length, counts in matching:
        normalizer = k1 * (1 - b + b * length / average_length)
        score = sum(idf[term] * count * (k1 + 1) / (count + normalizer) for term, count in counts.items())
        ranked.append((score, chunk))
    return [chunk for _, chunk in heapq.nlargest(limit, ranked, key=lambda row: row[0])]


def reciprocal_rank_fusion(vector: list[dict], keyword: list[dict], k: int = 60) -> list[dict]:
    candidates = {}
    for name, ranking in (("vector", vector), ("bm25", keyword)):
        for rank, chunk in enumerate(ranking, 1):
            key = (chunk["chunk_id"], chunk["version"])
            entry = candidates.setdefault(key, {**chunk, "retrieval_ranks": {}})
            entry["retrieval_ranks"].setdefault(name, rank)

    def order(chunk):
        ranks = chunk["retrieval_ranks"]
        return (-chunk["score"], ranks.get("bm25", math.inf), ranks.get("vector", math.inf), chunk["chunk_id"])

    for chunk in candidates.values():
        chunk["score"] = sum(1 / (k + rank) for rank in chunk["retrieval_ranks"].values())
    return sorted(candidates.values(), key=order)
