"""A deterministic, offline embedding model built on LlamaIndex's BaseEmbedding.

Real projects use a hosted or local neural embedding model. This one hashes
words into a fixed number of buckets (the "hashing trick") so that the starter
project and its tests run without network access or API keys. It still shows
the exact interface every LlamaIndex embedding integration implements.
"""

from __future__ import annotations

import hashlib
import math
import re

from llama_index.core.embeddings import BaseEmbedding
from pydantic import Field

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORD_TEXT = """
a an and are as at be by for from how i in is it of on or the to what when
who why with do does can my our we you your this that
"""
_STOPWORDS = frozenset(_STOPWORD_TEXT.split())


def tokens(text: str) -> list[str]:
    """Lower-case word tokens without common stop words."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class HashingEmbedding(BaseEmbedding):
    """Bag-of-words vectors via feature hashing, L2-normalised."""

    dim: int = Field(default=512, gt=0, description="Number of hash buckets.")

    @classmethod
    def class_name(cls) -> str:
        return "HashingEmbedding"

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in tokens(text):
            # md5 is stable across processes; Python's hash() is salted per run.
            digest = hashlib.md5(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._vector(text)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)
