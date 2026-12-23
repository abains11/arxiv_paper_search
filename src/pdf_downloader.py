import logging
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests  # type: ignore[import-untyped]

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
MAX_BACKOFF_SECONDS = 60
PDF_HEADER = b"%PDF-"


class _InvalidPDFError(Exception):
    """Raised when a response does not contain a recognizable PDF."""


class PDFDownloader:
    """Manages PDF downloads with retry logic and year-based organization."""

    def __init__(
        self,
        storage_path: str = "./data/pdfs",
        max_retries: int = 3,
        timeout: int = 30,
    ):
        if not isinstance(storage_path, str) or not storage_path.strip():
            raise ValueError("storage_path must be a non-empty string")
        if (
            not isinstance(max_retries, int)
            or isinstance(max_retries, bool)
            or max_retries < 0
        ):
            raise ValueError("max_retries must be a non-negative integer")
        if (
            not isinstance(timeout, (int, float))
            or isinstance(timeout, bool)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a positive number")

        self.storage_path = Path(storage_path)
        self.max_retries = max_retries
        self.timeout = timeout

    def _get_pdf_path(self, arxiv_id: str, published_date: datetime) -> Path:
        """Generate a safe, year-organized storage path for a PDF."""
        if not isinstance(arxiv_id, str) or not arxiv_id.strip():
            raise ValueError("arxiv_id must be a non-empty string")
        if not isinstance(published_date, datetime):
            raise TypeError("published_date must be a datetime")

        safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", arxiv_id.strip())
        if safe_id in {".", ".."}:
            raise ValueError("arxiv_id does not contain a usable identifier")
        return self.storage_path / str(published_date.year) / f"{safe_id}.pdf"

    @staticmethod
    def _retry_delay(attempt: int, retry_after: str | None = None) -> float:
        backoff = min(2**attempt, MAX_BACKOFF_SECONDS)
        if retry_after:
            try:
                backoff = max(backoff, float(retry_after))
            except ValueError:
                logger.debug("Ignoring invalid Retry-After value %r", retry_after)
        return backoff

    def download_pdf(
        self,
        pdf_url: str,
        arxiv_id: str,
        published_date: datetime,
        force: bool = False,
    ) -> tuple[bool, Path | None, str | None]:
        """
        Download and validate a PDF, retrying transient failures with backoff.

        Returns (success, pdf_path, error_message).
        """
        if not isinstance(pdf_url, str) or not pdf_url.strip():
            raise ValueError("pdf_url must be a non-empty string")
        parsed_url = urlparse(pdf_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("pdf_url must be an absolute HTTP or HTTPS URL")
        if not isinstance(force, bool):
            raise TypeError("force must be a boolean")

        pdf_path = self._get_pdf_path(arxiv_id, published_date)
        if pdf_path.is_file() and not force and self._validate_pdf(pdf_path):
            return True, pdf_path, None

        try:
            pdf_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.exception("Could not create PDF storage directory %s", pdf_path.parent)
            return False, None, str(exc)

        last_error = "PDF download failed"
        for attempt in range(self.max_retries + 1):
            temporary_path: Path | None = None
            retry_after: str | None = None
            try:
                with requests.get(
                    pdf_url.strip(), stream=True, timeout=self.timeout
                ) as response:
                    if response.status_code in RETRYABLE_STATUS_CODES:
                        last_error = f"HTTP {response.status_code}"
                        retry_after = response.headers.get("Retry-After")
                        if attempt == self.max_retries:
                            return False, None, last_error
                    elif not 200 <= response.status_code < 300:
                        return False, None, f"HTTP {response.status_code}"
                    else:
                        with tempfile.NamedTemporaryFile(
                            mode="wb",
                            dir=pdf_path.parent,
                            prefix=f".{pdf_path.name}.",
                            suffix=".part",
                            delete=False,
                        ) as temporary_file:
                            temporary_path = Path(temporary_file.name)
                            for chunk in response.iter_content(chunk_size=64 * 1024):
                                if chunk:
                                    temporary_file.write(chunk)

                if temporary_path is not None:
                    if not self._validate_pdf(temporary_path):
                        raise _InvalidPDFError("Downloaded content is not a valid PDF")
                    temporary_path.replace(pdf_path)
                    return True, pdf_path, None
            except (requests.RequestException, OSError, _InvalidPDFError) as exc:
                last_error = str(exc) or exc.__class__.__name__
                if attempt == self.max_retries:
                    logger.error(
                        "PDF download failed for arXiv ID %s after %d attempts: %s",
                        arxiv_id,
                        attempt + 1,
                        last_error,
                    )
                    return False, None, last_error
                logger.warning(
                    "PDF download attempt %d/%d failed for arXiv ID %s: %s",
                    attempt + 1,
                    self.max_retries + 1,
                    arxiv_id,
                    last_error,
                )
            finally:
                if temporary_path is not None:
                    try:
                        temporary_path.unlink(missing_ok=True)
                    except OSError:
                        logger.exception(
                            "Could not remove temporary PDF file %s", temporary_path
                        )

            if attempt < self.max_retries:
                time.sleep(self._retry_delay(attempt, retry_after))

        return False, None, last_error

    def _validate_pdf(self, pdf_path: Path) -> bool:
        """Check that the file is non-empty and has a PDF header."""
        try:
            with pdf_path.open("rb") as pdf_file:
                header = pdf_file.read(1024)
        except OSError:
            return False
        return bool(header) and PDF_HEADER in header

    def get_storage_stats(self) -> dict[str, Any]:
        """Return PDF counts and byte totals, including per-year counts."""
        total_pdfs = 0
        total_size_bytes = 0
        pdfs_by_year: dict[str, int] = {}

        if self.storage_path.exists():
            for pdf_path in self.storage_path.rglob("*.pdf"):
                if not pdf_path.is_file():
                    continue
                size = pdf_path.stat().st_size
                total_pdfs += 1
                total_size_bytes += size
                year = pdf_path.parent.name
                pdfs_by_year[year] = pdfs_by_year.get(year, 0) + 1

        return {
            "total_pdfs": total_pdfs,
            "total_size_bytes": total_size_bytes,
            "pdfs_by_year": pdfs_by_year,
        }

    def cleanup_old_pdfs(self, days_to_keep: int = 90) -> int:
        """Remove PDFs whose filesystem modification time exceeds the age limit."""
        if (
            not isinstance(days_to_keep, int)
            or isinstance(days_to_keep, bool)
            or days_to_keep < 0
        ):
            raise ValueError("days_to_keep must be a non-negative integer")

        if not self.storage_path.exists():
            return 0

        cutoff = time.time() - days_to_keep * 24 * 60 * 60
        removed = 0
        for pdf_path in self.storage_path.rglob("*.pdf"):
            if pdf_path.is_file() and pdf_path.stat().st_mtime < cutoff:
                pdf_path.unlink()
                removed += 1
                logger.info("Removed old PDF %s", pdf_path)
        return removed
