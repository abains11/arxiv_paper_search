#!/usr/bin/env python3
"""Interactive command-line interface for the arXiv paper search system."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, NoReturn
from urllib.parse import quote

import click
import psycopg2
from dotenv import load_dotenv
from tabulate import tabulate

from src.arxiv_client import ArxivClient
from src.database import DatabaseManager
from src.embeddings import EmbeddingGenerator
from src.pdf_downloader import PDFDownloader
from src.search import PaperSearchEngine, SearchMode, SearchResult

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATEGORY_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]*$")


@click.group()
@click.pass_context
def cli(ctx: click.Context) -> None:
    """ArXiv Paper Search System - personal research tool."""
    load_dotenv(PROJECT_ROOT / "config" / ".env")
    ctx.ensure_object(dict)


def _db_config(ctx: click.Context) -> dict[str, Any]:
    cached = ctx.ensure_object(dict).get("db_config")
    if cached is not None:
        return cached

    required = ("DB_HOST", "DB_NAME", "DB_USER")
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise click.ClickException(
            "Missing database settings: " + ", ".join(missing)
        )
    try:
        port = int(os.getenv("DB_PORT", "5432"))
    except ValueError as exc:
        raise click.ClickException("DB_PORT must be an integer") from exc
    if not 1 <= port <= 65535:
        raise click.ClickException("DB_PORT must be between 1 and 65535")

    config = {
        "host": os.environ["DB_HOST"],
        "port": port,
        "dbname": os.environ["DB_NAME"],
        "user": os.environ["DB_USER"],
        "password": os.getenv("DB_PASSWORD") or None,
        "connect_timeout": 5,
    }
    ctx.ensure_object(dict)["db_config"] = config
    return config


def _embedding_generator(ctx: click.Context) -> EmbeddingGenerator:
    obj = ctx.ensure_object(dict)
    if "embedding_generator" not in obj:
        model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()
        device = os.getenv("EMBEDDING_DEVICE", "cpu").split("#", 1)[0].strip()
        try:
            obj["embedding_generator"] = EmbeddingGenerator(
                model_name,
                device=device or None,
            )
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
            raise click.ClickException(
                f"Could not initialize the embedding model: {exc}"
            ) from exc
    return obj["embedding_generator"]


def _search_engine(ctx: click.Context) -> PaperSearchEngine:
    obj = ctx.ensure_object(dict)
    if "search_engine" not in obj:
        try:
            obj["search_engine"] = PaperSearchEngine(
                _db_config(ctx),
                _embedding_generator(ctx),
            )
        except (TypeError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc
    return obj["search_engine"]


def _database_manager(ctx: click.Context) -> DatabaseManager:
    obj = ctx.ensure_object(dict)
    if "database_manager" not in obj:
        try:
            dimension = int(os.getenv("EMBEDDING_DIMENSION", "384"))
            obj["database_manager"] = DatabaseManager(
                _db_config(ctx),
                embedding_dimension=dimension,
            )
        except (TypeError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc
    return obj["database_manager"]


def _pdf_downloader() -> PDFDownloader:
    return PDFDownloader(storage_path=os.getenv("PDF_STORAGE_PATH", "./data/pdfs"))


def _handle_database_error(operation: str, error: psycopg2.Error) -> NoReturn:
    raise click.ClickException(f"{operation} failed: {error}") from error


@cli.command()
@click.option("--query", "-q", required=True, help="Search query")
@click.option(
    "--mode",
    "-m",
    type=click.Choice([mode.value for mode in SearchMode], case_sensitive=False),
    default=SearchMode.HYBRID.value,
    show_default=True,
    help="Search mode",
)
@click.option("--limit", "-l", type=click.IntRange(min=1), default=10, show_default=True)
@click.option("--authors", "-a", multiple=True, help="Filter by author name")
@click.option("--categories", "-c", multiple=True, help="Filter by arXiv category")
@click.option(
    "--days",
    "-d",
    type=click.IntRange(min=1),
    help="Only include papers published within the last N days",
)
@click.option("--export", "-e", "export_path", type=click.Path(path_type=Path))
@click.option(
    "--interactive/--no-interactive",
    default=False,
    help="Explore results and find similar papers interactively",
)
@click.pass_context
def search(
    ctx: click.Context,
    query: str,
    mode: str,
    limit: int,
    authors: tuple[str, ...],
    categories: tuple[str, ...],
    days: int | None,
    export_path: Path | None,
    interactive: bool,
) -> None:
    """Search stored papers."""
    filters: dict[str, Any] = {}
    if authors:
        filters["authors"] = list(authors)
    if categories:
        filters["categories"] = list(categories)
    if days is not None:
        filters["date_from"] = (
            datetime.now(UTC).date() - timedelta(days=days)
        ).isoformat()

    try:
        results = _search_engine(ctx).search(
            query=query,
            mode=SearchMode(mode.lower()),
            limit=limit,
            filters=filters or None,
        )
    except psycopg2.Error as exc:
        _handle_database_error("Search", exc)
    except (TypeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    display_results(results)
    if export_path is not None:
        export_results(results, export_path)
    if interactive and results:
        explore_results(ctx, results)


def display_results(results: list[SearchResult]) -> None:
    """Display search results as a compact table."""
    if not results:
        click.echo("No papers found.")
        return

    rows = [
        [
            index,
            result.arxiv_id,
            result.title,
            ", ".join(result.authors[:3]),
            result.published_date[:10],
            f"{result.score:.4f}",
        ]
        for index, result in enumerate(results, start=1)
    ]
    click.echo(
        tabulate(
            rows,
            headers=["#", "arXiv ID", "Title", "Authors", "Published", "Score"],
            tablefmt="grid",
            maxcolwidths=[None, 18, 60, 35, 10, 8],
            disable_numparse=True,
        )
    )


def explore_results(
    ctx: click.Context,
    results: list[SearchResult],
) -> None:
    """Prompt for a result and provide details, similarity, and download actions."""
    while True:
        selection = click.prompt(
            "Paper number to explore (q to stop)",
            default="q",
            show_default=False,
        ).strip()
        if selection.casefold() in {"q", "quit"}:
            return
        if not selection.isdigit() or not 1 <= int(selection) <= len(results):
            click.echo(f"Choose a number from 1 to {len(results)}, or q.")
            continue

        result = results[int(selection) - 1]
        show_paper_details(result)
        action = click.prompt(
            "Action",
            type=click.Choice(["similar", "download", "back", "quit"]),
            default="back",
            show_choices=True,
        )
        if action == "similar":
            find_similar(ctx, result)
        elif action == "download":
            download_papers(ctx, [result])
        elif action == "quit":
            return


def show_paper_details(result: SearchResult) -> None:
    """Show metadata and the chunks that matched a search."""
    click.echo(f"\n{result.title}")
    click.echo(f"arXiv: {result.arxiv_id}")
    click.echo(f"Published: {result.published_date}")
    click.echo(f"Authors: {', '.join(result.authors) or 'Unknown'}")
    click.echo(f"Categories: {', '.join(result.categories) or 'Unknown'}")
    click.echo(f"\nAbstract:\n{result.abstract or 'No abstract stored.'}")
    if result.matched_chunks:
        click.echo("\nMatched text:")
        for chunk in result.matched_chunks:
            index = chunk.get("chunk_index", "?")
            text = str(chunk.get("chunk_text", "")).strip()
            click.echo(f"\n[Chunk {index}]\n{text}")


def find_similar(ctx: click.Context, result: SearchResult) -> list[SearchResult]:
    """Find and display papers similar to the selected paper."""
    try:
        similar = _search_engine(ctx).find_similar_papers(result.paper_id)
    except psycopg2.Error as exc:
        _handle_database_error("Similar-paper search", exc)
    except (TypeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    if similar:
        display_results(similar)
    else:
        click.echo("No similar papers found.")
    return similar


def download_papers(
    ctx: click.Context,
    results: list[SearchResult],
) -> dict[str, str]:
    """Download PDFs for the selected search results."""
    del ctx
    downloader = _pdf_downloader()
    outcomes: dict[str, str] = {}
    for result in results:
        try:
            published_date = datetime.fromisoformat(result.published_date)
        except ValueError as exc:
            outcomes[result.arxiv_id] = f"Invalid publication date: {exc}"
            click.echo(f"{result.arxiv_id}: {outcomes[result.arxiv_id]}", err=True)
            continue

        pdf_url = f"https://arxiv.org/pdf/{quote(result.arxiv_id, safe='/')}"
        succeeded, path, error = downloader.download_pdf(
            pdf_url=pdf_url,
            arxiv_id=result.arxiv_id,
            published_date=published_date,
        )
        if succeeded and path is not None:
            outcomes[result.arxiv_id] = str(path)
            click.echo(f"Downloaded {result.arxiv_id}: {path}")
        else:
            outcomes[result.arxiv_id] = error or "Download failed"
            click.echo(f"Failed {result.arxiv_id}: {outcomes[result.arxiv_id]}", err=True)
    return outcomes


def export_results(results: list[SearchResult], filename: Path) -> None:
    """Write search results and matched chunks to a JSON file."""
    try:
        with filename.expanduser().open("w", encoding="utf-8") as output_file:
            json.dump(
                [asdict(result) for result in results],
                output_file,
                ensure_ascii=False,
                indent=2,
            )
            output_file.write("\n")
    except OSError as exc:
        raise click.ClickException(f"Could not export results: {exc}") from exc
    click.echo(f"Exported {len(results)} result(s) to {filename}")


@cli.command()
@click.option(
    "--categories",
    "-c",
    multiple=True,
    required=True,
    help="ArXiv categories to fetch (e.g., cs.LG, cs.AI)",
)
@click.option("--days", "-d", type=click.IntRange(min=1), default=7, show_default=True)
@click.option(
    "--max-papers",
    "-m",
    type=click.IntRange(min=0),
    default=100,
    show_default=True,
)
@click.option("--workers", type=click.IntRange(min=1), default=4, show_default=True)
@click.pass_context
def fetch(
    ctx: click.Context,
    categories: tuple[str, ...],
    days: int,
    max_papers: int,
    workers: int,
) -> None:
    """Fetch recent papers, download PDFs, and build their search embeddings."""
    normalized_categories = list(
        dict.fromkeys(category.strip() for category in categories)
    )
    if any(
        not CATEGORY_PATTERN.fullmatch(category)
        for category in normalized_categories
    ):
        raise click.BadParameter("categories must be valid arXiv category identifiers")

    today = datetime.now(UTC).date()
    start_date = today - timedelta(days=days)
    category_query = " OR ".join(
        f"cat:{category}" for category in normalized_categories
    )
    query = (
        f"({category_query}) AND "
        f"submittedDate:[{start_date:%Y%m%d}0000 TO {today:%Y%m%d}2359]"
    )

    try:
        from src.paper_processor import PaperProcessor

        processor = PaperProcessor(
            _db_config(ctx),
            ArxivClient(),
            _pdf_downloader(),
            max_workers=workers,
        )
        stats = processor.process_papers_batch(
            query=query,
            max_papers=max_papers,
            skip_existing=True,
        )
    except psycopg2.Error as exc:
        _handle_database_error("Paper fetch", exc)
    except (ImportError, OSError, TypeError, ValueError) as exc:
        raise click.ClickException(f"Paper fetch failed: {exc}") from exc

    click.echo(json.dumps(stats, indent=2, default=str))


@cli.command()
@click.pass_context
def stats(ctx: click.Context) -> None:
    """Show database and local PDF storage statistics."""
    try:
        database_stats = _database_manager(ctx).get_stats()
    except psycopg2.Error as exc:
        _handle_database_error("Statistics", exc)
    pdf_stats = _pdf_downloader().get_storage_stats()

    click.echo("Database")
    click.echo(
        tabulate(
            database_stats.items(),
            headers=["Metric", "Count"],
            tablefmt="grid",
        )
    )
    click.echo("\nPDF storage")
    click.echo(f"Files: {pdf_stats['total_pdfs']}")
    click.echo(f"Size: {pdf_stats['total_size_bytes']:,} bytes")
    if pdf_stats["pdfs_by_year"]:
        click.echo(
            tabulate(
                sorted(pdf_stats["pdfs_by_year"].items()),
                headers=["Year", "PDFs"],
                tablefmt="grid",
            )
        )


@cli.command()
@click.option("--init", "initialize", is_flag=True, help="Initialize database schema")
@click.option("--rebuild-index", is_flag=True, help="Rebuild the vector HNSW index")
@click.option("--cleanup", is_flag=True, help="Remove old local PDF files")
@click.option(
    "--days-to-keep",
    type=click.IntRange(min=0),
    default=90,
    show_default=True,
    help="PDF age threshold used with --cleanup",
)
@click.pass_context
def manage(
    ctx: click.Context,
    initialize: bool,
    rebuild_index: bool,
    cleanup: bool,
    days_to_keep: int,
) -> None:
    """Initialize the database, rebuild its vector index, or clean old PDFs."""
    if not (initialize or rebuild_index or cleanup):
        raise click.UsageError(
            "choose at least one of --init, --rebuild-index, or --cleanup"
        )

    if initialize:
        try:
            _database_manager(ctx).initialize()
        except psycopg2.Error as exc:
            _handle_database_error("Database initialization", exc)
        click.echo("Database schema initialized.")

    if rebuild_index:
        try:
            _database_manager(ctx).rebuild_vector_index()
        except psycopg2.Error as exc:
            _handle_database_error("Vector index rebuild", exc)
        click.echo("Vector index rebuilt.")

    if cleanup:
        try:
            removed = _pdf_downloader().cleanup_old_pdfs(days_to_keep)
        except OSError as exc:
            raise click.ClickException(f"PDF cleanup failed: {exc}") from exc
        click.echo(f"Removed {removed} PDF file(s).")


if __name__ == "__main__":
    cli()
