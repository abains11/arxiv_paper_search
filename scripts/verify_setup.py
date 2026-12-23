#!/usr/bin/env python3
"""Verify Python dependencies, PostgreSQL/pgvector, and the embedding model."""

import importlib
import os
import re
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOKEN_PATTERN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)
PACKAGE_IMPORTS = {
    "arxiv": "arxiv",
    "feedparser": "feedparser",
    "PyMuPDF": "fitz",
    "psycopg2-binary": "psycopg2",
    "sentence-transformers": "sentence_transformers",
    "requests": "requests",
    "numpy": "numpy",
    "tqdm": "tqdm",
    "python-dotenv": "dotenv",
    "click": "click",
    "tabulate": "tabulate",
}


def report_error(check_name, error):
    """Print a failure and any underlying exception that explains it."""
    causes = []
    seen = set()
    current = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        causes.append(f"{type(current).__name__}: {current}")
        current = current.__cause__ or current.__context__

    print(f"FAIL {check_name}: " + " (caused by ".join(causes) + ")" * (len(causes) - 1))


def check_python():
    """Verify that the active interpreter is Python 3.13 or newer."""
    if sys.version_info < (3, 13):
        report_error("Python", f"Python 3.13+ required; found {sys.version.split()[0]}")
        return False

    print(f"PASS Python {sys.version.split()[0]}")
    return True


def check_imports():
    """Verify required packages are installed and importable."""
    results = {}
    for package, module in PACKAGE_IMPORTS.items():
        try:
            importlib.import_module(module)
            installed_version = version(package)
        except (ImportError, OSError, PackageNotFoundError) as error:
            report_error(package, error)
            results[package] = False
        else:
            print(f"PASS {package} {installed_version}")
            results[package] = True
    return results


def check_postgresql():
    """Verify PostgreSQL connectivity and the pgvector extension."""
    try:
        import psycopg2
    except ImportError as error:
        report_error("PostgreSQL", error)
        return False

    required_settings = ("DB_HOST", "DB_NAME", "DB_USER")
    missing_settings = [key for key in required_settings if not os.getenv(key)]
    if missing_settings:
        report_error("PostgreSQL", f"Missing config: {', '.join(missing_settings)}")
        return False

    try:
        port = int(os.getenv("DB_PORT", "5432"))
        connection = psycopg2.connect(
            host=os.environ["DB_HOST"],
            port=port,
            dbname=os.environ["DB_NAME"],
            user=os.environ["DB_USER"],
            password=os.getenv("DB_PASSWORD") or None,
            connect_timeout=5,
        )
        try:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT
                        EXISTS (
                            SELECT 1
                            FROM pg_extension
                            WHERE extname = %s
                        ),
                        (
                            SELECT format_type(attribute.atttypid, attribute.atttypmod)
                            FROM pg_attribute AS attribute
                            JOIN pg_class AS relation
                                ON relation.oid = attribute.attrelid
                            JOIN pg_namespace AS schema
                                ON schema.oid = relation.relnamespace
                            WHERE schema.nspname = %s
                                AND relation.relname = %s
                                AND attribute.attname = %s
                                AND NOT attribute.attisdropped
                        ),
                        EXISTS (
                            SELECT 1
                            FROM pg_indexes
                            WHERE schemaname = %s
                                AND tablename = %s
                                AND indexdef ILIKE %s
                                AND indexdef ILIKE %s
                        )
                    """,
                    (
                        "vector",
                        "public",
                        "paper_chunks",
                        "embedding",
                        "public",
                        "paper_chunks",
                        "%USING hnsw%",
                        "%vector_cosine_ops%",
                    ),
                )
                vector_installed, embedding_type, cosine_hnsw_index = cursor.fetchone()
        finally:
            connection.close()
    except (ValueError, psycopg2.Error) as error:
        report_error("PostgreSQL", error)
        return False

    if not vector_installed:
        report_error("pgvector", "The vector extension is not enabled in the database.")
        return False

    expected_dimension = os.getenv("EMBEDDING_DIMENSION", "384")
    expected_type = f"vector({expected_dimension})"
    if embedding_type != expected_type:
        report_error(
            "Vector storage",
            f"public.paper_chunks.embedding must be {expected_type}; "
            f"found {embedding_type or 'no such column'}.",
        )
        return False
    if not cosine_hnsw_index:
        report_error(
            "Vector storage",
            "public.paper_chunks is missing a cosine HNSW index on its embedding.",
        )
        return False

    print(
        f"PASS PostgreSQL, pgvector, and {expected_type} cosine HNSW storage "
        f"in {os.environ['DB_NAME']!r}"
    )
    return True


def check_model_download(import_results):
    """Verify the configured sentence-transformer model can encode text."""
    required_packages = ("sentence-transformers", "numpy")
    failed_packages = [name for name in required_packages if not import_results[name]]
    if failed_packages:
        print(
            "SKIP Embedding model: imports failed for "
            + ", ".join(failed_packages)
        )
        return False

    try:
        import numpy
        from sentence_transformers import SentenceTransformer

        model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        device = os.getenv("EMBEDDING_DEVICE", "cpu").split("#", 1)[0].strip()
        model = SentenceTransformer(model_name, device=device or "cpu")
        embedding = model.encode("setup verification", convert_to_numpy=True)
        if embedding.size == 0 or not numpy.isfinite(embedding).all():
            raise ValueError("Model returned an empty or non-finite embedding.")
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
        report_error("Embedding model", error)
        return False

    print(f"PASS Embedding model {model_name!r} loaded (dimension {embedding.shape[-1]})")
    return True

def calculate_chunk_parameters(
    text: str,
    target_tokens: int = 768,
    overlap_tokens: int = 128,
) -> list[dict]:
    """Split text into overlapping chunks with database-ready metadata.

    Token counts use a lightweight word-and-punctuation estimate rather than
    the embedding model's tokenizer.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(target_tokens, int) or isinstance(target_tokens, bool):
        raise TypeError("target_tokens must be an integer")
    if not isinstance(overlap_tokens, int) or isinstance(overlap_tokens, bool):
        raise TypeError("overlap_tokens must be an integer")
    if target_tokens < 1:
        raise ValueError("target_tokens must be greater than zero")
    if overlap_tokens < 0 or overlap_tokens >= target_tokens:
        raise ValueError("overlap_tokens must be non-negative and less than target_tokens")

    tokens = list(TOKEN_PATTERN.finditer(text))
    chunks = []
    step = target_tokens - overlap_tokens

    for chunk_index, token_start in enumerate(range(0, len(tokens), step)):
        token_end = min(token_start + target_tokens, len(tokens))
        first_token = tokens[token_start]
        last_token = tokens[token_end - 1]
        chunks.append(
            {
                "chunk_index": chunk_index,
                "chunk_text": text[first_token.start() : last_token.end()],
                "chunk_tokens": token_end - token_start,
                "char_start": first_token.start(),
                "char_end": last_token.end(),
            }
        )
        if token_end == len(tokens):
            break

    return chunks

def main():
    """Run all environment verification checks and return a process status."""
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / "config" / ".env")
    except ImportError as error:
        report_error("python-dotenv", error)

    python_ok = check_python()
    import_results = check_imports()
    postgres_ok = check_postgresql()
    model_ok = check_model_download(import_results)
    checks = (python_ok, all(import_results.values()), postgres_ok, model_ok)
    if all(checks):
        print("\nAll setup checks passed.")
        return 0

    print("\nOne or more setup checks failed.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
