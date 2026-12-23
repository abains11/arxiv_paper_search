#!/usr/bin/env python3
"""Initialize the PostgreSQL schema from ordered SQL files."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

import psycopg2
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_DIRECTORY = PROJECT_ROOT / "init_scripts"
logger = logging.getLogger(__name__)


def _database_config() -> dict[str, Any]:
    required = ("DB_HOST", "DB_NAME", "DB_USER")
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise ValueError("Missing database settings: " + ", ".join(missing))

    try:
        port = int(os.getenv("DB_PORT", "5432"))
        dimension = int(os.getenv("EMBEDDING_DIMENSION", "384"))
    except ValueError as exc:
        raise ValueError("DB_PORT and EMBEDDING_DIMENSION must be integers") from exc
    if not 1 <= port <= 65535:
        raise ValueError("DB_PORT must be between 1 and 65535")
    if dimension != 384:
        raise ValueError("the schema uses 384-dimensional embeddings")

    return {
        "host": os.environ["DB_HOST"],
        "port": port,
        "dbname": os.environ["DB_NAME"],
        "user": os.environ["DB_USER"],
        "password": os.getenv("DB_PASSWORD") or None,
        "connect_timeout": 5,
    }


def initialize_database() -> list[str]:
    """Apply numbered SQL scripts transactionally and return their names."""
    scripts = sorted(SCHEMA_DIRECTORY.glob("*.sql"))
    if not scripts:
        raise FileNotFoundError(f"No schema scripts found in {SCHEMA_DIRECTORY}")
    script_contents = [
        (sql_file.name, sql_file.read_text(encoding="utf-8"))
        for sql_file in scripts
    ]

    connection = psycopg2.connect(**_database_config())
    try:
        with connection.cursor() as cursor:
            for _filename, sql in script_contents:
                cursor.execute(sql)
        connection.commit()
    except (OSError, psycopg2.Error):
        connection.rollback()
        logger.exception("Database schema initialization failed")
        raise
    finally:
        connection.close()

    return [filename for filename, _sql in script_contents]


def main() -> int:
    """Load project environment settings, initialize the schema, and report status."""
    load_dotenv(PROJECT_ROOT / "config" / ".env")
    try:
        applied = initialize_database()
    except (FileNotFoundError, OSError, ValueError, psycopg2.Error) as exc:
        print(f"Database setup failed: {exc}", file=sys.stderr)
        return 1

    for filename in applied:
        print(f"Applied {filename}")
    print("Database schema initialized.")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())