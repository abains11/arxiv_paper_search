from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import psycopg2
from psycopg2.extras import RealDictCursor

if TYPE_CHECKING:
    from src.embeddings import EmbeddingGenerator

logger = logging.getLogger(__name__)


class SearchMode(Enum):
    VECTOR = "vector"
    HYBRID = "hybrid"
    KEYWORD = "keyword"


@dataclass
class SearchResult:
    """Structured search result."""

    paper_id: int
    arxiv_id: str
    title: str
    abstract: str
    authors: list[str]
    score: float
    matched_chunks: list[dict[str, Any]]
    published_date: str
    categories: list[str]


class PaperSearchEngine:
    """Search papers by vector similarity, PostgreSQL full text, or both."""

    FILTER_KEYS: ClassVar[frozenset[str]] = frozenset(
        {"authors", "categories", "date_from", "date_to", "min_score"}
    )
    MAX_CHUNKS_PER_PAPER = 3
    VECTOR_OVERSAMPLE_FACTOR = 25
    MIN_VECTOR_CANDIDATES = 100

    def __init__(
        self,
        db_config: dict[str, Any],
        embedding_generator: EmbeddingGenerator,
    ):
        if not isinstance(db_config, dict) or not db_config:
            raise ValueError("db_config must be a non-empty dictionary")
        if not callable(
            getattr(embedding_generator, "generate_query_embedding", None)
        ):
            raise TypeError("embedding_generator must generate query embeddings")

        self.db_config = dict(db_config)
        self.embedding_generator = embedding_generator

    def search(
        self,
        query: str,
        mode: SearchMode = SearchMode.HYBRID,
        limit: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Search in vector, hybrid, or keyword mode with metadata filters."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not isinstance(limit, int) or isinstance(limit, bool):
            raise TypeError("limit must be an integer")
        if limit < 0:
            raise ValueError("limit must be non-negative")
        if not isinstance(mode, SearchMode):
            try:
                mode = SearchMode(mode)
            except (TypeError, ValueError) as exc:
                raise ValueError("mode must be a SearchMode value") from exc

        self._build_filter_clause(filters)
        if limit == 0:
            return []
        if mode is SearchMode.VECTOR:
            return self._vector_search(query.strip(), limit, filters)
        if mode is SearchMode.KEYWORD:
            return self._keyword_search(query.strip(), limit, filters)
        return self._hybrid_search(query.strip(), limit, filters)

    def _vector_search(
        self,
        query: str,
        limit: int,
        filters: dict[str, Any] | None,
    ) -> list[SearchResult]:
        """Find papers by cosine similarity of stored chunk embeddings."""
        query_vector = np.asarray(
            self.embedding_generator.generate_query_embedding(query),
            dtype=np.float32,
        )
        return self._vector_search_by_embedding(query_vector, limit, filters)

    def _vector_search_by_embedding(
        self,
        query_vector: np.ndarray,
        limit: int,
        filters: dict[str, Any] | None,
        exclude_paper_id: int | None = None,
    ) -> list[SearchResult]:
        vector = np.asarray(query_vector, dtype=np.float32)
        if (
            vector.ndim != 1
            or vector.size == 0
            or not np.isfinite(vector).all()
        ):
            raise ValueError("query embedding must be a finite, non-empty vector")

        where_clause, filter_params = self._build_filter_clause(filters)
        if exclude_paper_id is not None:
            where_clause += " AND paper.id <> %s"
            filter_params.append(exclude_paper_id)

        vector_literal = "[" + ",".join(repr(float(value)) for value in vector) + "]"
        candidate_limit = max(
            limit * self.VECTOR_OVERSAMPLE_FACTOR,
            self.MIN_VECTOR_CANDIDATES,
        )
        min_score = self._min_score(filters)
        sql = f"""
            WITH query_embedding AS (
                SELECT %s::vector AS value
            ),
            matched_chunks AS (
                SELECT
                    chunk.paper_id,
                    chunk.chunk_index,
                    chunk.chunk_text,
                    1.0 - (chunk.embedding <=> query_embedding.value) AS score
                FROM paper_chunks AS chunk
                JOIN papers AS paper ON paper.id = chunk.paper_id
                CROSS JOIN query_embedding
                WHERE chunk.embedding IS NOT NULL
                    {where_clause}
                ORDER BY chunk.embedding <=> query_embedding.value
                LIMIT %s
            ),
            ranked_papers AS (
                SELECT paper_id, MAX(score) AS score
                FROM matched_chunks
                GROUP BY paper_id
                HAVING MAX(score) >= %s
                ORDER BY score DESC
                LIMIT %s
            )
            SELECT
                paper.id AS paper_id,
                paper.arxiv_id,
                paper.title,
                paper.abstract,
                COALESCE(
                    (
                        SELECT array_agg(author.name ORDER BY author.name)
                        FROM paper_authors AS link
                        JOIN authors AS author ON author.id = link.author_id
                        WHERE link.paper_id = paper.id
                    ),
                    ARRAY[]::text[]
                ) AS authors,
                ranked_papers.score,
                COALESCE(
                    (
                        SELECT json_agg(
                            json_build_object(
                                'chunk_index', top_chunk.chunk_index,
                                'chunk_text', top_chunk.chunk_text,
                                'score', top_chunk.score
                            )
                            ORDER BY top_chunk.score DESC
                        )
                        FROM (
                            SELECT chunk_index, chunk_text, score
                            FROM matched_chunks
                            WHERE paper_id = paper.id
                            ORDER BY score DESC
                            LIMIT %s
                        ) AS top_chunk
                    ),
                    '[]'::json
                ) AS matched_chunks,
                paper.published_date::text AS published_date,
                COALESCE(paper.categories, ARRAY[]::text[]) AS categories
            FROM ranked_papers
            JOIN papers AS paper ON paper.id = ranked_papers.paper_id
            ORDER BY ranked_papers.score DESC
        """
        params = [
            vector_literal,
            *filter_params,
            candidate_limit,
            min_score,
            limit,
            self.MAX_CHUNKS_PER_PAPER,
        ]
        return self._execute_search(sql, params)

    def _hybrid_search(
        self,
        query: str,
        limit: int,
        filters: dict[str, Any] | None,
    ) -> list[SearchResult]:
        """Combine semantic and PostgreSQL full-text results."""
        metadata_filters = dict(filters or {})
        min_score = metadata_filters.pop("min_score", None)
        candidate_limit = min(limit * 3, 1000)
        vector_results = self._vector_search(
            query,
            candidate_limit,
            metadata_filters,
        )
        keyword_results = self._keyword_search(
            query,
            candidate_limit,
            metadata_filters,
        )
        results = self._combine_results(
            vector_results,
            keyword_results,
            vector_weight=0.65,
            keyword_weight=0.35,
        )
        if min_score is not None:
            results = [result for result in results if result.score >= min_score]
        return results[:limit]

    def _keyword_search(
        self,
        query: str,
        limit: int,
        filters: dict[str, Any] | None,
    ) -> list[SearchResult]:
        """Rank papers using PostgreSQL's English full-text search."""
        where_clause, filter_params = self._build_filter_clause(filters)
        min_score = self._min_score(filters)
        sql = f"""
            WITH search_query AS (
                SELECT plainto_tsquery('english', %s) AS value
            ),
            matched_chunks AS (
                SELECT
                    paper.id AS paper_id,
                    chunk.chunk_index,
                    chunk.chunk_text,
                    ts_rank_cd(
                        to_tsvector(
                            'english',
                            concat_ws(
                                ' ',
                                COALESCE(paper.title, ''),
                                COALESCE(paper.abstract, ''),
                                COALESCE(chunk.chunk_text, '')
                            )
                        ),
                        search_query.value
                    )::double precision AS score
                FROM papers AS paper
                LEFT JOIN paper_chunks AS chunk ON chunk.paper_id = paper.id
                CROSS JOIN search_query
                WHERE to_tsvector(
                    'english',
                    concat_ws(
                        ' ',
                        COALESCE(paper.title, ''),
                        COALESCE(paper.abstract, ''),
                        COALESCE(chunk.chunk_text, '')
                    )
                ) @@ search_query.value
                    {where_clause}
            ),
            ranked_papers AS (
                SELECT paper_id, MAX(score) AS score
                FROM matched_chunks
                GROUP BY paper_id
                HAVING MAX(score) >= %s
                ORDER BY score DESC
                LIMIT %s
            )
            SELECT
                paper.id AS paper_id,
                paper.arxiv_id,
                paper.title,
                paper.abstract,
                COALESCE(
                    (
                        SELECT array_agg(author.name ORDER BY author.name)
                        FROM paper_authors AS link
                        JOIN authors AS author ON author.id = link.author_id
                        WHERE link.paper_id = paper.id
                    ),
                    ARRAY[]::text[]
                ) AS authors,
                ranked_papers.score,
                COALESCE(
                    (
                        SELECT json_agg(
                            json_build_object(
                                'chunk_index', top_chunk.chunk_index,
                                'chunk_text', top_chunk.chunk_text,
                                'score', top_chunk.score
                            )
                            ORDER BY top_chunk.score DESC
                        )
                        FROM (
                            SELECT chunk_index, chunk_text, score
                            FROM matched_chunks
                            WHERE paper_id = paper.id
                                AND chunk_index IS NOT NULL
                            ORDER BY score DESC
                            LIMIT %s
                        ) AS top_chunk
                    ),
                    '[]'::json
                ) AS matched_chunks,
                paper.published_date::text AS published_date,
                COALESCE(paper.categories, ARRAY[]::text[]) AS categories
            FROM ranked_papers
            JOIN papers AS paper ON paper.id = ranked_papers.paper_id
            ORDER BY ranked_papers.score DESC
        """
        params = [
            query,
            *filter_params,
            min_score,
            limit,
            self.MAX_CHUNKS_PER_PAPER,
        ]
        return self._execute_search(sql, params)

    def _build_filter_clause(
        self,
        filters: dict[str, Any] | None,
    ) -> tuple[str, list[Any]]:
        """Build parameterized filters for author names, categories, and dates."""
        if filters is None:
            return "", []
        if not isinstance(filters, dict):
            raise TypeError("filters must be a dictionary or None")
        unknown = set(filters) - self.FILTER_KEYS
        if unknown:
            raise ValueError(f"unsupported search filters: {', '.join(sorted(unknown))}")

        clauses = []
        params: list[Any] = []
        authors = self._normalize_filter_values(filters, "authors")
        if authors:
            clauses.append(
                """
                EXISTS (
                    SELECT 1
                    FROM paper_authors AS link
                    JOIN authors AS author ON author.id = link.author_id
                    WHERE link.paper_id = paper.id
                        AND lower(author.name) = ANY(%s)
                )
                """
            )
            params.append([author.casefold() for author in authors])

        categories = self._normalize_filter_values(filters, "categories")
        if categories:
            clauses.append("paper.categories && %s")
            params.append(categories)

        date_from = self._normalize_date_filter(filters.get("date_from"), "date_from")
        date_to = self._normalize_date_filter(filters.get("date_to"), "date_to")
        if date_from and date_to and date_from > date_to:
            raise ValueError("date_from must not be later than date_to")
        if date_from:
            clauses.append("paper.published_date >= %s::date")
            params.append(date_from)
        if date_to:
            clauses.append(
                "paper.published_date < (%s::date + INTERVAL '1 day')"
            )
            params.append(date_to)

        self._min_score(filters)
        if not clauses:
            return "", params
        return " AND " + " AND ".join(clauses), params

    def _combine_results(
        self,
        vector_results: list[SearchResult],
        keyword_results: list[SearchResult],
        vector_weight: float,
        keyword_weight: float,
    ) -> list[SearchResult]:
        """Combine normalized scores and merge matched chunks by paper."""
        weights = (vector_weight, keyword_weight)
        if any(
            not isinstance(weight, (int, float))
            or isinstance(weight, bool)
            or not math.isfinite(weight)
            or weight < 0
            for weight in weights
        ):
            raise ValueError("search weights must be finite non-negative numbers")
        total_weight = vector_weight + keyword_weight
        if total_weight <= 0:
            raise ValueError("at least one search weight must be positive")

        def normalized_scores(
            results: list[SearchResult],
        ) -> dict[int, float]:
            if not results:
                return {}
            scores = [result.score for result in results]
            low, high = min(scores), max(scores)
            if high == low:
                return {result.paper_id: 1.0 for result in results}
            return {
                result.paper_id: (result.score - low) / (high - low)
                for result in results
            }

        vector_scores = normalized_scores(vector_results)
        keyword_scores = normalized_scores(keyword_results)
        results_by_id = {
            result.paper_id: result
            for result in [*vector_results, *keyword_results]
        }
        source_results: dict[int, list[SearchResult]] = {}
        for source_result in [*vector_results, *keyword_results]:
            source_results.setdefault(source_result.paper_id, []).append(source_result)

        combined = []
        for paper_id, result in results_by_id.items():
            score = (
                vector_weight * vector_scores.get(paper_id, 0.0)
                + keyword_weight * keyword_scores.get(paper_id, 0.0)
            ) / total_weight
            chunks_by_key: dict[tuple[Any, str], dict[str, Any]] = {}
            for candidate in source_results[paper_id]:
                for chunk in candidate.matched_chunks:
                    key = (chunk.get("chunk_index"), chunk.get("chunk_text", ""))
                    previous = chunks_by_key.get(key)
                    if previous is None or float(chunk.get("score", 0.0)) > float(
                        previous.get("score", 0.0)
                    ):
                        chunks_by_key[key] = chunk
            merged_chunks = sorted(
                chunks_by_key.values(),
                key=lambda chunk: float(chunk.get("score", 0.0)),
                reverse=True,
            )[: self.MAX_CHUNKS_PER_PAPER]
            combined.append(
                SearchResult(
                    paper_id=result.paper_id,
                    arxiv_id=result.arxiv_id,
                    title=result.title,
                    abstract=result.abstract,
                    authors=result.authors,
                    score=float(score),
                    matched_chunks=merged_chunks,
                    published_date=result.published_date,
                    categories=result.categories,
                )
            )
        return sorted(combined, key=lambda result: result.score, reverse=True)

    def find_similar_papers(
        self,
        paper_id: int,
        limit: int = 10,
    ) -> list[SearchResult]:
        """Find papers closest to the mean embedding of a paper's chunks."""
        if not isinstance(paper_id, int) or isinstance(paper_id, bool) or paper_id < 1:
            raise ValueError("paper_id must be a positive integer")
        if not isinstance(limit, int) or isinstance(limit, bool):
            raise TypeError("limit must be an integer")
        if limit < 0:
            raise ValueError("limit must be non-negative")
        if limit == 0:
            return []

        connection = psycopg2.connect(**self.db_config)
        try:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT embedding
                    FROM paper_chunks
                    WHERE paper_id = %s AND embedding IS NOT NULL
                    ORDER BY chunk_index
                    """,
                    (paper_id,),
                )
                rows = cursor.fetchall()
        except psycopg2.Error:
            logger.exception("Could not load embeddings for paper %s", paper_id)
            raise
        finally:
            connection.close()

        if not rows:
            return []
        vectors = [self._parse_vector(row[0]) for row in rows]
        dimensions = {vector.shape[0] for vector in vectors}
        if len(dimensions) != 1:
            raise ValueError("stored paper embeddings have inconsistent dimensions")
        query_vector = np.mean(np.stack(vectors), axis=0, dtype=np.float32)
        return self._vector_search_by_embedding(
            query_vector,
            limit,
            filters=None,
            exclude_paper_id=paper_id,
        )

    def _execute_search(
        self,
        query: str,
        params: list[Any],
    ) -> list[SearchResult]:
        """Execute a parameterized search query and map rows to result objects."""
        connection = psycopg2.connect(**self.db_config)
        try:
            with connection.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(query, params)
                rows = cursor.fetchall()
        except psycopg2.Error:
            logger.exception("Paper search query failed")
            raise
        finally:
            connection.close()
        return [self._row_to_result(row) for row in rows]

    @staticmethod
    def _row_to_result(row: dict[str, Any]) -> SearchResult:
        matched_chunks = row.get("matched_chunks") or []
        if isinstance(matched_chunks, str):
            matched_chunks = json.loads(matched_chunks)
        return SearchResult(
            paper_id=int(row["paper_id"]),
            arxiv_id=str(row["arxiv_id"]),
            title=str(row["title"] or ""),
            abstract=str(row["abstract"] or ""),
            authors=list(row.get("authors") or []),
            score=float(row["score"]),
            matched_chunks=list(matched_chunks),
            published_date=str(row.get("published_date") or ""),
            categories=list(row.get("categories") or []),
        )

    @staticmethod
    def _normalize_filter_values(
        filters: dict[str, Any],
        name: str,
    ) -> list[str]:
        values = filters.get(name)
        if values is None:
            return []
        if not isinstance(values, list) or any(
            not isinstance(value, str) or not value.strip() for value in values
        ):
            raise ValueError(f"{name} must be a list of non-empty strings")
        return list(dict.fromkeys(value.strip() for value in values))

    @staticmethod
    def _normalize_date_filter(value: Any, name: str) -> date | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise TypeError(f"{name} must be an ISO-8601 date string")
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{name} must use YYYY-MM-DD format") from exc

    @staticmethod
    def _min_score(filters: dict[str, Any] | None) -> float:
        if not filters or filters.get("min_score") is None:
            return -1.0
        score = filters["min_score"]
        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(score)
            or not -1.0 <= score <= 1.0
        ):
            raise ValueError("min_score must be a finite number between -1 and 1")
        return float(score)

    @staticmethod
    def _parse_vector(value: Any) -> np.ndarray:
        if isinstance(value, str):
            vector = np.fromstring(value.strip().strip("[]"), sep=",", dtype=np.float32)
        else:
            vector = np.asarray(value, dtype=np.float32)
        if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
            raise ValueError("stored embedding is not a valid vector")
        return vector