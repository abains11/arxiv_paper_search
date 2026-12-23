from __future__ import annotations

import logging
import re
import threading
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Self, cast

import numpy as np
import psycopg2
from psycopg2.extras import execute_batch

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Generate sentence embeddings in batches and cache repeated text."""

    _instance: EmbeddingGenerator | None = None
    _instance_lock = threading.Lock()
    _initialization_lock = threading.RLock()
    _configuration: tuple[str, int, int, str | None]

    def __new__(cls, *_args, **_kwargs) -> Self:
        del _args, _kwargs
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
            return cast(Self, cls._instance)

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 32,
        cache_size: int = 10_000,
        device: str | None = None,
    ):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise TypeError("batch_size must be an integer")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not isinstance(cache_size, int) or isinstance(cache_size, bool):
            raise TypeError("cache_size must be an integer")
        if cache_size < 0:
            raise ValueError("cache_size must be non-negative")
        if device is not None and (not isinstance(device, str) or not device.strip()):
            raise ValueError("device must be None or a non-empty string")

        model_name = model_name.strip()
        device = device.strip() if device else None
        configuration = (model_name, batch_size, cache_size, device)

        with self._initialization_lock:
            if getattr(self, "_initialized", False):
                if configuration != self._configuration:
                    raise ValueError(
                        "EmbeddingGenerator is a singleton and is already "
                        "initialized with a different configuration"
                    )
                return

            from sentence_transformers import SentenceTransformer

            self.model: SentenceTransformer = SentenceTransformer(
                model_name,
                device=device,
            )
            self.model_name = model_name
            self.batch_size = batch_size
            self.cache_size = cache_size
            self.device = device
            self._configuration = configuration
            self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
            self._encoding_lock = threading.Lock()
            self._initialized = True

    def generate_embeddings(
        self,
        texts: list[str],
        show_progress: bool = True,
    ) -> np.ndarray:
        """Generate a 2D float32 array, reusing cached vectors where possible."""
        if not isinstance(texts, list):
            raise TypeError("texts must be a list of strings")
        if not isinstance(show_progress, bool):
            raise TypeError("show_progress must be a boolean")
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("every item in texts must be a string")

        normalized = [self._preprocess_text(text) for text in texts]
        if any(not text for text in normalized):
            raise ValueError("texts must not contain empty or whitespace-only values")
        if not normalized:
            dimension = self.model.get_embedding_dimension() or 0
            return np.empty((0, dimension), dtype=np.float32)

        with self._encoding_lock:
            output_rows: list[np.ndarray | None] = [None] * len(normalized)
            missing: dict[str, list[int]] = {}
            for index, text in enumerate(normalized):
                cached = self._cache.get(text)
                if cached is not None:
                    self._cache.move_to_end(text)
                    output_rows[index] = cached
                else:
                    missing.setdefault(text, []).append(index)

            if missing:
                unique_texts = list(missing)
                reused_count = len(normalized) - sum(
                    len(indices) for indices in missing.values()
                )
                logger.debug(
                    "Embedding %d unique texts; reusing %d vectors from cache "
                    "or duplicate inputs",
                    len(unique_texts),
                    reused_count,
                )
                generated = self.model.encode(
                    unique_texts,
                    batch_size=self.batch_size,
                    show_progress_bar=show_progress,
                    convert_to_numpy=True,
                )
                vectors = np.asarray(generated, dtype=np.float32)
                if vectors.ndim == 1 and len(unique_texts) == 1:
                    vectors = vectors.reshape(1, -1)
                if (
                    vectors.ndim != 2
                    or vectors.shape[0] != len(unique_texts)
                    or vectors.shape[1] == 0
                    or not np.isfinite(vectors).all()
                ):
                    raise ValueError("Embedding model returned invalid vectors")

                expected_dimension = self.model.get_embedding_dimension()
                if expected_dimension and vectors.shape[1] != expected_dimension:
                    raise ValueError(
                        "Embedding model returned an unexpected vector dimension"
                    )

                for text, vector in zip(unique_texts, vectors, strict=True):
                    vector = vector.copy()
                    for index in missing[text]:
                        output_rows[index] = vector
                    if self.cache_size:
                        self._cache[text] = vector
                        self._cache.move_to_end(text)
                        while len(self._cache) > self.cache_size:
                            self._cache.popitem(last=False)

            rows: list[np.ndarray] = []
            for row in output_rows:
                if row is None:
                    raise RuntimeError("Embedding generation did not produce every vector")
                rows.append(row)
            return np.stack(rows).astype(np.float32, copy=False)

    def _preprocess_text(self, text: str) -> str:
        """Normalize whitespace and remove null bytes without altering math."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return re.sub(r"\s+", " ", text.replace("\x00", " ")).strip()

    def generate_query_embedding(self, query: str) -> np.ndarray:
        """Generate one embedding for a search query."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        return self.generate_embeddings([query], show_progress=False)[0]

class EmbeddingPipeline:
    """Complete pipeline for generating and storing embeddings."""

    def __init__(
        self,
        db_config: dict[str, Any],
        embedding_generator: EmbeddingGenerator,
        batch_size: int = 100,
    ):
        if not isinstance(db_config, dict) or not db_config:
            raise ValueError("db_config must be a non-empty dictionary")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise TypeError("batch_size must be an integer")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not callable(getattr(embedding_generator, "generate_embeddings", None)):
            raise TypeError("embedding_generator must generate embeddings")

        self.db_config = dict(db_config)
        self.embedding_generator = embedding_generator
        self.batch_size = batch_size

    def process_paper(
        self,
        paper_id: int,
        chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Embed TextChunker output, replace its stored chunks, and report flags."""
        if not isinstance(paper_id, int) or isinstance(paper_id, bool) or paper_id < 1:
            raise ValueError("paper_id must be a positive integer")
        if not isinstance(chunks, list):
            raise TypeError("chunks must be a list")
        if not chunks:
            return {
                "paper_id": paper_id,
                "chunks_processed": 0,
                "math_chunks": 0,
                "code_chunks": 0,
                "reference_chunks": 0,
                "embedding_dimension": 0,
            }

        normalized_chunks = self._normalize_chunks(chunks)
        all_embeddings = self._generate_chunk_embeddings(normalized_chunks)
        self._store_chunks_with_embeddings(
            paper_id,
            normalized_chunks,
            all_embeddings,
        )

        texts = [chunk["chunk_text"] for chunk in normalized_chunks]
        return {
            "paper_id": paper_id,
            "chunks_processed": len(normalized_chunks),
            "math_chunks": sum(self._detect_math(text) for text in texts),
            "code_chunks": sum(self._detect_code(text) for text in texts),
            "reference_chunks": sum(self._detect_references(text) for text in texts),
            "embedding_dimension": int(all_embeddings.shape[1]),
        }

    def generate_chunk_embeddings(
        self,
        chunks: list[dict[str, Any]],
    ) -> np.ndarray:
        """Generate vectors for validated chunk data without storing it."""
        normalized_chunks = self._normalize_chunks(chunks)
        if not normalized_chunks:
            return self.embedding_generator.generate_embeddings(
                [],
                show_progress=False,
            )
        return self._generate_chunk_embeddings(normalized_chunks)

    def _normalize_chunks(
        self,
        chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Validate chunk text and indexes before embedding or persistence."""
        if not isinstance(chunks, list):
            raise TypeError("chunks must be a list")
        normalized_chunks = []
        seen_indices = set()
        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                raise TypeError("each chunk must be a dictionary")
            text = chunk.get("chunk_text")
            chunk_index = chunk.get("chunk_index", index)
            if not isinstance(text, str) or not text.strip():
                raise ValueError("each chunk must contain non-empty chunk_text")
            if (
                not isinstance(chunk_index, int)
                or isinstance(chunk_index, bool)
                or chunk_index < 0
            ):
                raise ValueError("chunk_index must be a non-negative integer")
            if chunk_index in seen_indices:
                raise ValueError("chunk_index values must be unique within a paper")
            seen_indices.add(chunk_index)
            normalized_chunks.append(
                {
                    **chunk,
                    "chunk_index": chunk_index,
                    "chunk_text": text,
                }
            )
        return normalized_chunks

    def _generate_chunk_embeddings(
        self,
        chunks: list[dict[str, Any]],
    ) -> np.ndarray:
        """Generate and validate vectors in configured batches."""
        embeddings = []
        for start in range(0, len(chunks), self.batch_size):
            chunk_batch = chunks[start : start + self.batch_size]
            batch_embeddings = np.asarray(
                self.embedding_generator.generate_embeddings(
                    [chunk["chunk_text"] for chunk in chunk_batch],
                    show_progress=False,
                ),
                dtype=np.float32,
            )
            if (
                batch_embeddings.ndim != 2
                or batch_embeddings.shape[0] != len(chunk_batch)
                or batch_embeddings.shape[1] == 0
                or not np.isfinite(batch_embeddings).all()
            ):
                raise ValueError("Embedding generator returned invalid vectors")
            embeddings.append(batch_embeddings)
        return np.concatenate(embeddings, axis=0)

    def _store_chunks_with_embeddings(
        self,
        paper_id: int,
        chunks: list[dict[str, Any]],
        embeddings: np.ndarray,
        cursor: Any | None = None,
    ) -> None:
        """Atomically replace a paper's chunks with their pgvector embeddings."""
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("embedding rows must match the number of chunks")
        if vectors.shape[1] == 0 or not np.isfinite(vectors).all():
            raise ValueError("embeddings must be finite, non-empty vectors")

        rows = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            rows.append(
                (
                    paper_id,
                    chunk["chunk_index"],
                    chunk["chunk_text"],
                    "[" + ",".join(repr(float(value)) for value in vector) + "]",
                )
            )

        def write_chunks(db_cursor: Any) -> None:
            db_cursor.execute(
                "DELETE FROM paper_chunks WHERE paper_id = %s",
                (paper_id,),
            )
            execute_batch(
                db_cursor,
                """
                INSERT INTO paper_chunks (
                    paper_id, chunk_index, chunk_text, embedding
                )
                VALUES (%s, %s, %s, %s::vector)
                """,
                rows,
                page_size=self.batch_size,
            )

        if cursor is not None:
            write_chunks(cursor)
            return

        connection = psycopg2.connect(**self.db_config)
        try:
            with connection.cursor() as chunk_cursor:
                write_chunks(chunk_cursor)
            connection.commit()
        except Exception:
            connection.rollback()
            logger.exception("Could not store chunks for paper %s", paper_id)
            raise
        finally:
            connection.close()

    def _detect_math(self, text: str) -> bool:
        """Detect mathematical content in text."""
        return bool(
            re.search(
                r"[∀-⋿⟀-⟯⦀-⧿]|\\(?:sum|prod|int|frac|sqrt|alpha|beta|gamma|"
                r"theta|lambda|mu|sigma|omega|infty|partial|nabla)"
                r"(?=[^A-Za-z]|$)|\b[A-Za-z]\s*(?:=|≤|≥|≈|≠)\s*[A-Za-z0-9]",
                text,
            )
        )

    def _detect_code(self, text: str) -> bool:
        """Detect code snippets in text."""
        if "```" in text or "~~~" in text:
            return True
        code_lines = re.findall(
            r"(?im)^\s*(?:def|class|import|from|return|for|while|if|else|"
            r"function|const|let|var|public|static|#include)\b.*$",
            text,
        )
        return len(code_lines) >= 2 or len(re.findall(r"[{};]", text)) >= 3

    def _detect_references(self, text: str) -> bool:
        """Detect reference citations in text."""
        return bool(
            re.search(r"\b(?:references|bibliography)\b", text, re.IGNORECASE)
            or re.search(r"\[\s*\d+(?:\s*[,;–-]\s*\d+)*\s*\]", text)
            or re.search(
                r"\([A-Z][A-Za-z'-]+(?:\s+et\s+al\.)?,?\s+(?:19|20)\d{2}[a-z]?\)",
                text,
            )
            or re.search(r"\bdoi:\s*\S+", text, re.IGNORECASE)
        )

    def process_pending_papers(self, limit: int = 10) -> dict[str, Any]:
        """Process papers that need embedding generation."""
        if not isinstance(limit, int) or isinstance(limit, bool):
            raise TypeError("limit must be an integer")
        if limit < 0:
            raise ValueError("limit must be non-negative")
        if limit == 0:
            return {
                "pending_papers": 0,
                "processed_papers": 0,
                "failed_papers": 0,
                "chunks_processed": 0,
                "errors": [],
            }

        connection = psycopg2.connect(**self.db_config)
        try:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT DISTINCT paper_id
                    FROM paper_chunks
                    WHERE embedding IS NULL
                    ORDER BY paper_id
                    LIMIT %s
                    """,
                    (limit,),
                )
                paper_ids = [row[0] for row in cursor.fetchall()]
        finally:
            connection.close()

        stats: dict[str, Any] = {
            "pending_papers": len(paper_ids),
            "processed_papers": 0,
            "failed_papers": 0,
            "chunks_processed": 0,
            "errors": [],
        }

        for paper_id in paper_ids:
            try:
                connection = psycopg2.connect(**self.db_config)
                try:
                    with connection.cursor() as cursor:
                        cursor.execute(
                            """
                            SELECT chunk_index, chunk_text
                            FROM paper_chunks
                            WHERE paper_id = %s
                            ORDER BY chunk_index
                            """,
                            (paper_id,),
                        )
                        chunks = [
                            {"chunk_index": row[0], "chunk_text": row[1]}
                            for row in cursor.fetchall()
                        ]
                finally:
                    connection.close()

                result = self.process_paper(paper_id, chunks)
                stats["processed_papers"] += 1
                stats["chunks_processed"] += result["chunks_processed"]
            except Exception as exc:
                stats["failed_papers"] += 1
                stats["errors"].append(
                    {"paper_id": paper_id, "error": str(exc)}
                )
                logger.exception("Could not process pending paper %s", paper_id)

        return stats