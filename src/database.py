from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import psycopg2

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Create and inspect the PostgreSQL schema used by the paper pipeline."""

    VECTOR_INDEX = "idx_chunks_embedding"
    SCHEMA_DIRECTORY = Path(__file__).resolve().parents[1] / "init_scripts"

    def __init__(
        self,
        db_config: dict[str, Any],
        embedding_dimension: int = 384,
    ):
        if not isinstance(db_config, dict) or not db_config:
            raise ValueError("db_config must be a non-empty dictionary")
        if (
            not isinstance(embedding_dimension, int)
            or isinstance(embedding_dimension, bool)
            or embedding_dimension != 384
        ):
            raise ValueError("the database schema uses 384-dimensional embeddings")

        self.db_config = dict(db_config)
        self.embedding_dimension = embedding_dimension

    def initialize(self) -> None:
        """Create the schema from the shared ordered SQL scripts."""
        scripts = sorted(self.SCHEMA_DIRECTORY.glob("*.sql"))
        if not scripts:
            raise FileNotFoundError(
                f"No schema scripts found in {self.SCHEMA_DIRECTORY}"
            )

        connection = psycopg2.connect(**self.db_config)
        try:
            with connection.cursor() as cursor:
                for sql_file in scripts:
                    cursor.execute(sql_file.read_text(encoding="utf-8"))
            connection.commit()
        except (OSError, psycopg2.Error):
            connection.rollback()
            logger.exception("Could not initialize the paper database schema")
            raise
        finally:
            connection.close()

    def rebuild_vector_index(self) -> None:
        """Rebuild the cosine HNSW index without blocking reads and writes."""
        connection = psycopg2.connect(**self.db_config)
        try:
            connection.autocommit = True
            with connection.cursor() as cursor:
                cursor.execute(
                    f"REINDEX INDEX CONCURRENTLY {self.VECTOR_INDEX}"
                )
        except psycopg2.Error:
            logger.exception("Could not rebuild the paper embedding index")
            raise
        finally:
            connection.close()

    def get_stats(self) -> dict[str, int]:
        """Return counts for papers, authors, chunks, and embedded chunks."""
        connection = psycopg2.connect(**self.db_config)
        try:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT
                        (SELECT COUNT(*) FROM papers),
                        (SELECT COUNT(*) FROM authors),
                        (SELECT COUNT(*) FROM paper_chunks),
                        (
                            SELECT COUNT(*)
                            FROM paper_chunks
                            WHERE embedding IS NOT NULL
                        )
                    """
                )
                papers, authors, chunks, embedded_chunks = cursor.fetchone()
        except psycopg2.Error:
            logger.exception("Could not read paper database statistics")
            raise
        finally:
            connection.close()

        return {
            "papers": papers,
            "authors": authors,
            "chunks": chunks,
            "embedded_chunks": embedded_chunks,
        }