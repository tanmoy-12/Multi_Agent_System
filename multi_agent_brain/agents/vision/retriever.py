"""Hybrid retrieval over document chunks.

Dense embeddings alone are the wrong tool for a large part of real document questions.
Asked for "invoice 8842-B" or "the figure in row 3", a semantic model happily returns a
passage that is *about* invoices while missing the one containing the literal string. So
retrieval runs two independent rankers and fuses them:

* **Dense** (sentence-transformers) catches paraphrase: "how much did it cost" -> "price".
* **Lexical** (Okapi BM25, no extra dependency) catches exact identifiers, numbers, names.

Fusion is Reciprocal Rank Fusion, which needs no score calibration between the two and so
cannot be skewed by one ranker's scale. Rare literal terms from the query additionally
promote chunks that contain them verbatim.

If the embedding model cannot be loaded (no local copy, no network), retrieval degrades to
lexical-only and says so, rather than silently returning nothing.
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .chunker import Chunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-/]*")

# Words too common to carry retrieval signal; kept small on purpose, since aggressive
# stop-word removal destroys exact-phrase matching.
_STOPWORDS = frozenset("""
a an and are as at be been but by for from has have how in into is it its of on or
that the their there these this to was were what when where which who why will with
do does did can could should would you your i me my we our us they them he she his her
please tell give show find about any some all
""".split())


def tokenize(text: str) -> List[str]:
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text or "")]


def content_terms(text: str) -> List[str]:
    return [t for t in tokenize(text) if t not in _STOPWORDS and len(t) > 1]


def _is_literal_term(term: str) -> bool:
    """Identifier-like terms must match literally to be useful."""
    return bool(re.search(r"\d", term)) or "-" in term or "_" in term or "." in term


@dataclass
class RetrievalConfig:
    top_k: int = 8
    # Candidates pulled from each ranker before fusion.
    candidate_k: int = 24
    rrf_k: int = 60
    # Cosine similarity above which a chunk counts as semantically on-topic.
    dense_evidence_threshold: float = 0.34
    # Fraction of the query's content terms that must appear literally for the lexical
    # ranker alone to count as evidence.
    lexical_evidence_coverage: float = 0.5
    literal_boost: float = 0.6


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    dense_score: Optional[float] = None
    lexical_score: Optional[float] = None
    matched_terms: Tuple[str, ...] = ()

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id


@dataclass
class RetrievalReport:
    """Everything the agent needs to decide whether the evidence is good enough."""
    results: List[RetrievedChunk]
    dense_available: bool
    max_dense_score: Optional[float]
    query_terms: Tuple[str, ...]
    covered_terms: Tuple[str, ...]
    notes: List[str]

    @property
    def term_coverage(self) -> float:
        if not self.query_terms:
            return 0.0
        return len(self.covered_terms) / len(self.query_terms)

    def has_evidence(self, config: RetrievalConfig) -> bool:
        if not self.results:
            return False
        if (self.max_dense_score is not None
                and self.max_dense_score >= config.dense_evidence_threshold):
            return True
        return self.term_coverage >= config.lexical_evidence_coverage


class _BM25:
    """Okapi BM25 over the chunk corpus."""

    def __init__(self, corpus_tokens: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_count = len(corpus_tokens)
        self.doc_len = [len(t) for t in corpus_tokens]
        self.avg_len = (sum(self.doc_len) / self.doc_count) if self.doc_count else 0.0
        self.term_freqs: List[Counter] = [Counter(t) for t in corpus_tokens]
        df: Counter = Counter()
        for tokens in corpus_tokens:
            df.update(set(tokens))
        self.doc_freq = df
        self.idf: Dict[str, float] = {
            term: math.log(1 + (self.doc_count - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query_tokens: Sequence[str]) -> List[float]:
        scores = [0.0] * self.doc_count
        if not self.doc_count or self.avg_len == 0:
            return scores
        for index in range(self.doc_count):
            freqs = self.term_freqs[index]
            length = self.doc_len[index]
            total = 0.0
            for term in query_tokens:
                tf = freqs.get(term, 0)
                if not tf:
                    continue
                idf = self.idf.get(term, 0.0)
                denominator = tf + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                total += idf * (tf * (self.k1 + 1)) / denominator
            scores[index] = total
        return scores


class HybridRetriever:
    def __init__(self, embedding_provider=None, config: Optional[RetrievalConfig] = None):
        self.config = config or RetrievalConfig()
        self._embedder = embedding_provider
        self._embedder_failed = False
        self.chunks: List[Chunk] = []
        self._bm25: Optional[_BM25] = None
        self._corpus_tokens: List[List[str]] = []
        self._matrix = None  # numpy array of unit-normalised chunk embeddings
        self.notes: List[str] = []

    @property
    def dense_available(self) -> bool:
        return self._matrix is not None

    # -- embedding plumbing -------------------------------------------------------
    def _get_embedder(self):
        if self._embedder is not None or self._embedder_failed:
            return self._embedder
        try:
            from ...embeddings.sentence_transformer import SentenceTransformerEmbeddingProvider
            self._embedder = SentenceTransformerEmbeddingProvider()
        except Exception as exc:
            # Running offline without a cached model is an expected condition, not a bug.
            self._embedder_failed = True
            self.notes.append(
                f"Semantic search unavailable ({type(exc).__name__}); "
                "using keyword search only.")
            logger.warning("Embedding provider unavailable, falling back to BM25: %s", exc)
        return self._embedder

    def _embed_many(self, texts: List[str]):
        embedder = self._get_embedder()
        if embedder is None:
            return None
        try:
            import numpy as np
            vectors = embedder.embed_batch(texts)
            matrix = np.asarray(vectors, dtype="float32")
            if matrix.ndim != 2 or matrix.shape[0] != len(texts):
                raise ValueError(f"unexpected embedding shape {matrix.shape}")
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            return matrix / norms
        except Exception as exc:
            self._embedder_failed = True
            self._embedder = None
            self.notes.append(
                f"Semantic search failed ({type(exc).__name__}); using keyword search only.")
            logger.warning("Embedding failed, falling back to BM25: %s", exc)
            return None

    # -- indexing -----------------------------------------------------------------
    def index(self, chunks: List[Chunk]) -> None:
        self.chunks = list(chunks)
        self.notes = []
        if not self.chunks:
            self._bm25 = None
            self._matrix = None
            return

        self._corpus_tokens = [tokenize(self._indexable_text(c)) for c in self.chunks]
        self._bm25 = _BM25(self._corpus_tokens)
        self._matrix = self._embed_many([self._indexable_text(c) for c in self.chunks])
        logger.info("Indexed %d chunks (dense=%s)", len(self.chunks), self._matrix is not None)

    @staticmethod
    def _indexable_text(chunk: Chunk) -> str:
        """Section headings are part of what a chunk is 'about', so they are indexed
        even though they are not part of its verbatim text."""
        header = " > ".join(chunk.section_path)
        return f"{header}\n{chunk.text}" if header else chunk.text

    # -- search -------------------------------------------------------------------
    def search(self, query: str, top_k: Optional[int] = None) -> RetrievalReport:
        top_k = top_k or self.config.top_k
        if not self.chunks:
            return RetrievalReport([], self._matrix is not None, None, (), (),
                                   list(self.notes) + ["The document produced no text chunks."])

        query_tokens = tokenize(query)
        query_terms = tuple(dict.fromkeys(content_terms(query)))

        lexical_scores: List[float] = (self._bm25.score(query_tokens) if self._bm25
                                       else [0.0] * len(self.chunks))
        dense_scores: Optional[List[float]] = self._dense_scores(query)

        lexical_ranks = _ranks(lexical_scores)
        dense_ranks = _ranks(dense_scores) if dense_scores is not None else None

        fused: List[RetrievedChunk] = []
        covered: Set[str] = set()
        for index, chunk in enumerate(self.chunks):
            score = 0.0
            if lexical_scores[index] > 0:
                score += 1.0 / (self.config.rrf_k + lexical_ranks[index])
            if dense_ranks is not None:
                score += 1.0 / (self.config.rrf_k + dense_ranks[index])

            haystack = self._indexable_text(chunk).lower()
            matched = tuple(t for t in query_terms if t in haystack)
            covered.update(matched)
            literal_hits = [t for t in matched if _is_literal_term(t)]
            if literal_hits:
                # An identifier present verbatim is strong evidence; rank fusion on its
                # own under-weights it because BM25 sees just another term.
                score += self.config.literal_boost * len(literal_hits) / (
                    self.config.rrf_k ** 0.5)

            if score <= 0:
                continue
            fused.append(RetrievedChunk(
                chunk=chunk,
                score=score,
                dense_score=(dense_scores[index] if dense_scores is not None else None),
                lexical_score=lexical_scores[index],
                matched_terms=matched,
            ))

        fused.sort(key=lambda r: (-r.score, r.chunk.ordinal))
        selected = fused[:top_k]

        max_dense = max(dense_scores) if dense_scores else None
        return RetrievalReport(
            results=selected,
            dense_available=dense_scores is not None,
            max_dense_score=max_dense,
            query_terms=query_terms,
            covered_terms=tuple(sorted(covered)),
            notes=list(self.notes),
        )

    def _dense_scores(self, query: str) -> Optional[List[float]]:
        if self._matrix is None:
            return None
        query_matrix = self._embed_many([query])
        if query_matrix is None:
            return None
        try:
            import numpy as np
            return (self._matrix @ query_matrix[0]).astype(float).tolist()
        except Exception as exc:
            logger.warning("Dense scoring failed: %s", exc)
            return None


def _ranks(scores: Optional[Sequence[float]]) -> List[int]:
    """Dense rank positions (1 = best); ties share the better position."""
    if scores is None:
        return []
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    ranks = [0] * len(scores)
    for position, index in enumerate(order, start=1):
        ranks[index] = position
    return ranks
