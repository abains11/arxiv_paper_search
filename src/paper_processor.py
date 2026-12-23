from __future__ import annotations

import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Empty, Queue
from typing import Any

import psycopg2
from psycopg2.extras import RealDictCursor

from src.arxiv_client import ArxivClient, ArxivPaper
from src.embeddings import EmbeddingGenerator, EmbeddingPipeline
from src.pdf_downloader import PDFDownloader
from src.pdf_extractor import PDFExtractor  # type: ignore[import-untyped]
from src.text_chunker import TextChunker

logger = logging.getLogger(__name__)


class PaperProcessor:
    """Orchestrates paper downloads, text extraction, embeddings, and storage."""

    def __init__(
        self,
        db_config: dict[str, Any],
        arxiv_client: ArxivClient,
        pdf_downloader: PDFDownloader,
        max_workers: int = 4,
    ):
        if not isinstance(db_config, dict) or not db_config:
            raise ValueError("db_config must be a non-empty dictionary")
        if (
            not isinstance(max_workers, int)
            or isinstance(max_workers, bool)
            or max_workers < 1
        ):
            raise ValueError("max_workers must be a positive integer")

        self.db_config = dict(db_config)
        self.arxiv_client = arxiv_client
        self.pdf_downloader = pdf_downloader
        self.pdf_extractor = PDFExtractor()
        self.text_chunker = TextChunker()
        self.max_workers = max_workers
        self._queue: Queue[dict[str, Any]] = Queue()
        self._batch_lock = threading.Lock()
        self.embedding_pipeline: EmbeddingPipeline | None = None
        self._embedding_lock = threading.Lock()

    def process_papers_batch(
        self,
        query: str,
        max_papers: int = 100,
        skip_existing: bool = True,
    ) -> dict[str, Any]:
        """Search and process papers concurrently, isolating failures per paper."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if (
            not isinstance(max_papers, int)
            or isinstance(max_papers, bool)
            or max_papers < 0
        ):
            raise ValueError("max_papers must be a non-negative integer")
        if not isinstance(skip_existing, bool):
            raise TypeError("skip_existing must be a boolean")

        papers = list(
            self.arxiv_client.search_papers(
                query=query.strip(),
                max_results=max_papers,
            )
        )
        stats: dict[str, Any] = {
            "found": len(papers),
            "queued": 0,
            "skipped": 0,
            "processed": 0,
            "failed": 0,
            "errors": [],
        }
        if not papers:
            return stats

        connection = None
        try:
            connection = psycopg2.connect(**self.db_config)
            with self._batch_lock:
                self._queue = Queue()
                existing = self._get_existing_papers(connection, papers)
                for paper in papers:
                    if skip_existing and existing.get(paper.arxiv_id, False):
                        stats["skipped"] += 1
                        continue
                    self._queue.put({"paper": paper})
                    stats["queued"] += 1

                self._process_queue(connection, stats)
        except psycopg2.Error:
            logger.exception("Could not process paper batch due to a database error")
            raise
        finally:
            if connection is not None:
                connection.close()

        return stats

    def _get_existing_papers(
        self,
        connection: Any,
        papers: list[ArxivPaper],
    ) -> dict[str, bool]:
        """Return whether each known paper already has stored chunks."""
        arxiv_ids = [paper.arxiv_id for paper in papers]
        with connection.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                """
                SELECT paper.arxiv_id,
                       EXISTS (
                           SELECT 1
                           FROM paper_chunks AS chunk
                           WHERE chunk.paper_id = paper.id
                       ) AS is_processed
                FROM papers AS paper
                WHERE paper.arxiv_id = ANY(%s)
                """,
                (arxiv_ids,),
            )
            return {
                row["arxiv_id"]: row["is_processed"] for row in cursor.fetchall()
            }

    def _upsert_paper(self, cursor: Any, paper: ArxivPaper) -> int:
        """Insert or update paper metadata and synchronize its authors."""
        cursor.execute(
            """
            INSERT INTO papers (
                arxiv_id, title, abstract, authors, categories,
                primary_category, published_date, updated_date, pdf_url,
                comment, journal_ref, doi
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (arxiv_id) DO UPDATE SET
                title = EXCLUDED.title,
                abstract = EXCLUDED.abstract,
                authors = EXCLUDED.authors,
                categories = EXCLUDED.categories,
                primary_category = EXCLUDED.primary_category,
                published_date = EXCLUDED.published_date,
                updated_date = EXCLUDED.updated_date,
                pdf_url = EXCLUDED.pdf_url,
                comment = EXCLUDED.comment,
                journal_ref = EXCLUDED.journal_ref,
                doi = EXCLUDED.doi
            RETURNING id
            """,
            (
                paper.arxiv_id,
                paper.title,
                paper.abstract,
                paper.authors,
                paper.categories,
                paper.primary_category,
                paper.published_date,
                paper.updated_date,
                paper.pdf_url,
                paper.comment,
                paper.journal_ref,
                paper.doi,
            ),
        )
        paper_db_id = cursor.fetchone()["id"]

        cursor.execute("DELETE FROM paper_authors WHERE paper_id = %s", (paper_db_id,))
        for author_name in dict.fromkeys(paper.authors):
            normalized_name = " ".join(author_name.casefold().split())
            cursor.execute(
                """
                INSERT INTO authors (name, normalized_name)
                VALUES (%s, %s)
                ON CONFLICT (normalized_name) DO NOTHING
                RETURNING id
                """,
                (author_name, normalized_name),
            )
            author = cursor.fetchone()
            if author is None:
                cursor.execute(
                    "SELECT id FROM authors WHERE normalized_name = %s",
                    (normalized_name,),
                )
                author = cursor.fetchone()
            if author is None:
                raise RuntimeError(f"Could not find or create author {author_name!r}")

            cursor.execute(
                """
                INSERT INTO paper_authors (paper_id, author_id)
                VALUES (%s, %s)
                ON CONFLICT DO NOTHING
                """,
                (paper_db_id, author["id"]),
            )

        return paper_db_id

    def _process_queue(self, conn: Any, stats: dict[str, Any]) -> None:
        """Run download/extraction/embedding tasks concurrently and store results."""
        futures = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            while True:
                try:
                    item = self._queue.get_nowait()
                except Empty:
                    break
                futures[executor.submit(self._process_download, item)] = item

            for future in as_completed(futures):
                item = futures[future]
                paper = item["paper"]
                try:
                    succeeded = future.result()
                    if not succeeded:
                        raise RuntimeError(item.get("error", "Paper processing failed"))

                    with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                        paper_db_id = self._upsert_paper(cursor, paper)
                        self._get_embedding_pipeline()._store_chunks_with_embeddings(
                            paper_db_id,
                            item["chunks"],
                            item["embeddings"],
                            cursor=cursor,
                        )
                    conn.commit()
                    stats["processed"] += 1
                except Exception as exc:
                    conn.rollback()
                    stats["failed"] += 1
                    stats["errors"].append(
                        {"arxiv_id": paper.arxiv_id, "error": str(exc)}
                    )
                    logger.exception("Failed to process arXiv paper %s", paper.arxiv_id)
                finally:
                    self._queue.task_done()

    def _process_download(self, item: dict[str, Any]) -> bool:
        """Download a paper, extract text, chunk it, and generate embeddings."""
        paper: ArxivPaper = item["paper"]
        try:
            success, pdf_path, error = self.pdf_downloader.download_pdf(
                pdf_url=paper.pdf_url,
                arxiv_id=paper.arxiv_id,
                published_date=paper.published_date,
            )
            if not success or pdf_path is None:
                raise RuntimeError(error or "PDF download failed")

            extracted = self.pdf_extractor.extract_paper_text(pdf_path)
            text = extracted["text"]
            chunks = self.text_chunker.chunk_paper(
                text,
                extracted.get("sections", []),
            )
            if not chunks:
                raise ValueError("No text chunks were generated from the PDF")
            pipeline = self._get_embedding_pipeline()
            embeddings = pipeline.generate_chunk_embeddings(chunks)
            item["chunks"] = chunks
            item["embeddings"] = embeddings
            item["pdf_path"] = pdf_path
            return True
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
            item["error"] = str(exc) or exc.__class__.__name__
            return False

    def _get_embedding_pipeline(self) -> EmbeddingPipeline:
        """Create the shared embedding pipeline when the first paper is ready."""
        with self._embedding_lock:
            if self.embedding_pipeline is None:
                model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
                device = (
                    os.getenv("EMBEDDING_DEVICE", "cpu")
                    .split("#", 1)[0]
                    .strip()
                )
                generator = EmbeddingGenerator(
                    model_name,
                    batch_size=32,
                    device=device or None,
                )
                self.embedding_pipeline = EmbeddingPipeline(
                    self.db_config,
                    generator,
                )
            return self.embedding_pipeline