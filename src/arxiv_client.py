import logging
import math
import re
import threading
import time
from collections.abc import Generator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import arxiv  # type: ignore[import-untyped]

logger = logging.getLogger(__name__)
MIN_RATE_LIMIT_SECONDS = 3.0
MAX_PAGE_SIZE = 2000
MAX_TOTAL_RESULTS = 300_000
ID_BATCH_SIZE = 100
CATEGORY_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]*$")

@dataclass
class ArxivPaper:
    """Structured representation of an ArXiv paper."""

    arxiv_id: str
    title: str
    abstract: str
    authors: list[str]
    categories: list[str]
    primary_category: str
    published_date: datetime
    updated_date: datetime
    pdf_url: str
    comment: str | None = None
    journal_ref: str | None = None
    doi: str | None = None


class ArxivClient:
    """ArXiv search API client with pagination, throttling, and retries.

    The arXiv package uses the Atom-based search API. OAI-PMH is a separate
    metadata-harvesting interface and is not used by this client.
    """

    def __init__(
        self,
        rate_limit_seconds: float = MIN_RATE_LIMIT_SECONDS,
        max_results_per_query: int = 100,
        num_retries: int = 3,
    ):
        if (
            not isinstance(rate_limit_seconds, (int, float))
            or isinstance(rate_limit_seconds, bool)
            or not math.isfinite(rate_limit_seconds)
            or rate_limit_seconds < MIN_RATE_LIMIT_SECONDS
        ):
            raise ValueError(
                f"rate_limit_seconds must be at least {MIN_RATE_LIMIT_SECONDS}"
            )
        if (
            not isinstance(max_results_per_query, int)
            or isinstance(max_results_per_query, bool)
            or not 1 <= max_results_per_query <= MAX_PAGE_SIZE
        ):
            raise ValueError(
                f"max_results_per_query must be between 1 and {MAX_PAGE_SIZE}"
            )
        if (
            not isinstance(num_retries, int)
            or isinstance(num_retries, bool)
            or num_retries < 0
        ):
            raise ValueError("num_retries must be a non-negative integer")

        self.rate_limit_seconds = float(rate_limit_seconds)
        self.max_results_per_query = max_results_per_query
        self._request_lock = threading.Lock()
        self._last_request_time: float | None = None
        self._client = arxiv.Client(
            page_size=max_results_per_query,
            delay_seconds=self.rate_limit_seconds,
            num_retries=num_retries,
        )

    def _rate_limit(self):
        """Throttle the start of separate queries; Client throttles each page."""
        with self._request_lock:
            now = time.monotonic()
            if self._last_request_time is not None:
                elapsed = now - self._last_request_time
                if elapsed < self.rate_limit_seconds:
                    time.sleep(self.rate_limit_seconds - elapsed)
            self._last_request_time = time.monotonic()

    @staticmethod
    def _to_paper(result: arxiv.Result) -> ArxivPaper:
        """Convert a result from arxiv.py to the application's paper model."""
        return ArxivPaper(
            arxiv_id=result.get_short_id(),
            title=result.title,
            abstract=result.summary,
            authors=[author.name for author in result.authors],
            categories=list(result.categories),
            primary_category=result.primary_category,
            published_date=result.published,
            updated_date=result.updated,
            pdf_url=result.pdf_url or "",
            comment=result.comment or None,
            journal_ref=result.journal_ref or None,
            doi=result.doi or None,
        )

    def search_papers(
        self,
        query: str,
        max_results: int | None = 100,
        sort_by: arxiv.SortCriterion = arxiv.SortCriterion.SubmittedDate,
        sort_order: arxiv.SortOrder = arxiv.SortOrder.Descending,
    ) -> Generator[ArxivPaper, None, None]:
        """
        Yield papers matching arXiv's search-query syntax, with automatic
        pagination and the configured request throttling/retries.

        Examples:
        - 'cat:cs.LG' - Machine learning papers
        - 'au:Bengio' - Papers by author
        - 'ti:transformer' - Title contains word
        - 'cat:cs.LG AND (ti:attention OR ti:transformer)' - Complex query
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if max_results is not None and (
            not isinstance(max_results, int)
            or isinstance(max_results, bool)
            or not 0 <= max_results <= MAX_TOTAL_RESULTS
        ):
            raise ValueError(
                f"max_results must be None or an integer between 0 and {MAX_TOTAL_RESULTS}"
            )
        if max_results == 0:
            return

        search = arxiv.Search(
            query=query.strip(),
            max_results=max_results,
            sort_by=sort_by,
            sort_order=sort_order,
        )
        self._rate_limit()
        try:
            for result in self._client.results(search):
                yield self._to_paper(result)
        except Exception:
            logger.exception("ArXiv search failed for query %r", query)
            raise

    def fetch_by_ids(self, arxiv_ids: list[str]) -> list[ArxivPaper]:
        """Fetch papers by ID, batching IDs to keep request URLs manageable."""
        if not isinstance(arxiv_ids, list) or any(
            not isinstance(arxiv_id, str) or not arxiv_id.strip()
            for arxiv_id in arxiv_ids
        ):
            raise ValueError("arxiv_ids must contain non-empty strings")

        unique_ids = list(dict.fromkeys(arxiv_id.strip() for arxiv_id in arxiv_ids))
        papers: list[ArxivPaper] = []
        for start in range(0, len(unique_ids), ID_BATCH_SIZE):
            id_batch = unique_ids[start : start + ID_BATCH_SIZE]
            search = arxiv.Search(
                id_list=id_batch,
                max_results=len(id_batch),
                sort_by=arxiv.SortCriterion.Relevance,
            )
            self._rate_limit()
            try:
                papers.extend(
                    self._to_paper(result) for result in self._client.results(search)
                )
            except Exception:
                logger.exception("ArXiv ID lookup failed for batch starting at %d", start)
                raise
        return papers

    def search_recent_papers(
        self,
        categories: list[str],
        days_back: int = 7,
    ) -> Generator[ArxivPaper, None, None]:
        """Yield papers submitted within the last N days in the given categories."""
        if not isinstance(categories, list) or not categories:
            raise ValueError("categories must contain at least one arXiv category")
        if any(
            not isinstance(category, str)
            or not CATEGORY_PATTERN.fullmatch(category.strip())
            for category in categories
        ):
            raise ValueError("categories must be valid arXiv category identifiers")
        if (
            not isinstance(days_back, int)
            or isinstance(days_back, bool)
            or days_back < 1
        ):
            raise ValueError("days_back must be a positive integer")

        today = datetime.now(UTC).date()
        start_date = today - timedelta(days=days_back)
        category_query = " OR ".join(
            f"cat:{category.strip()}" for category in dict.fromkeys(categories)
        )
        date_query = f"submittedDate:[{start_date:%Y%m%d}0000 TO {today:%Y%m%d}2359]"
        yield from self.search_papers(
            query=f"({category_query}) AND {date_query}",
            max_results=None,
        )