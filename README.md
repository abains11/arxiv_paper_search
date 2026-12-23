# arXiv Paper Search

A command-line tool for discovering, downloading, processing, and searching arXiv research papers. It uses:

- **PostgreSQL** for paper metadata and full-text search
- **pgvector** for 384-dimensional semantic embeddings
- **Sentence Transformers** (`all-MiniLM-L6-v2`) for vector search
- **PyMuPDF** for PDF text extraction
- **Docker Compose** for an isolated, reproducible setup

The CLI can fetch recent papers, extract PDF text, generate embeddings, combine keyword and semantic search, inspect results, export JSON, and download selected PDFs.

## Features

- Fetch papers from arXiv by category and date range
- Download and extract text from PDFs
- Split papers into searchable text chunks
- Search with:
  - `hybrid` - combined PostgreSQL full-text and vector search
  - `vector` - semantic similarity
  - `keyword` - PostgreSQL full-text search
- Filter searches by author, category, and publication date
- Find papers similar to a selected result
- Export search results and matched text chunks to JSON
- Display database and local PDF-storage statistics

## Requirements

### Docker setup

- Docker Desktop or Docker Engine
- Docker Compose

### Native setup

- Python 3.13
- PostgreSQL 15 or later
- The PostgreSQL `pgvector` extension

## Clone the repository

```powershell
git clone https://github.com/abains11/arxiv_paper_search.git
cd arxiv_paper_search
```

SSH users can clone with:

```powershell
git clone git@github.com:abains11/arxiv_paper_search.git
```

## Docker setup

Docker is the recommended setup because it provides PostgreSQL and pgvector consistently.

Copy or create `config/.env`:

```dotenv
DB_HOST=localhost
DB_PORT=5432
DB_NAME=arxiv_papers
DB_USER=postgres
DB_PASSWORD=replace-with-a-strong-password

ARXIV_MAX_RESULTS=100
ARXIV_RATE_LIMIT=3

EMBEDDING_MODEL=all-MiniLM-L6-v2
EMBEDDING_BATCH_SIZE=32
EMBEDDING_DEVICE=cpu
EMBEDDING_DIMENSION=384

PDF_STORAGE_PATH=./data/pdfs
CACHE_PATH=./data/cache
LOG_PATH=./data/logs
```

Start PostgreSQL:

```powershell
docker compose --env-file config/.env up -d postgres
```

Build the CLI container:

```powershell
docker compose --env-file config/.env --profile cli build arxiv_app
```

Initialize the database:

```powershell
docker compose --env-file config/.env --profile cli run --rm --entrypoint python arxiv_app scripts/setup_db.py
```

Check the setup:

```powershell
docker compose --env-file config/.env --profile cli run --rm arxiv_app stats
```

The PostgreSQL service is bound to `127.0.0.1`, and database data is retained in the `postgres_data` Docker volume.

## Native setup

Create a virtual environment and install dependencies:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Configure `config/.env` for your PostgreSQL server. For a local PostgreSQL instance, use `DB_HOST=localhost`.

Initialize the database:

```powershell
python scripts/setup_db.py
```

Test the CLI without opening a database connection:

```powershell
python -m src.cli --help
```

Check database and PDF-storage statistics:

```powershell
python -m src.cli stats
```

## CLI usage

Show all commands and options:

```powershell
python -m src.cli --help
python -m src.cli fetch --help
python -m src.cli search --help
python -m src.cli manage --help
```

For Docker commands, prefix each CLI invocation with:

```powershell
docker compose --env-file config/.env --profile cli run --rm arxiv_app
```

For example:

```powershell
docker compose --env-file config/.env --profile cli run --rm arxiv_app stats
```

### Fetch papers

```powershell
python -m src.cli fetch `
  --categories cs.AI `
  --categories cs.LG `
  --days 7 `
  --max-papers 100 `
  --workers 4
```

Docker equivalent:

```powershell
docker compose --env-file config/.env --profile cli run --rm arxiv_app fetch --categories cs.AI --categories cs.LG --days 7 --max-papers 100
```

### Search papers

```powershell
python -m src.cli search --query "transformer interpretability" --mode hybrid --limit 10
```

Available search modes:

| Mode | Description |
|---|---|
| `hybrid` | Combine keyword and semantic search |
| `vector` | Use semantic embedding similarity |
| `keyword` | Use PostgreSQL full-text search |

Filter and export a search:

```powershell
python -m src.cli search `
  --query "graph neural networks" `
  --categories cs.LG `
  --authors "Leskovec" `
  --days 30 `
  --limit 20 `
  --export data/search-results.json
```

Explore results interactively:

```powershell
python -m src.cli search --query "retrieval augmented generation" --interactive
```

Interactive mode lets you inspect a paper, find similar papers, or download its PDF.

### Manage the database and PDFs

Initialize or refresh the schema:

```powershell
python -m src.cli manage --init
```

Rebuild the HNSW vector index:

```powershell
python -m src.cli manage --rebuild-index
```

Remove PDFs older than 90 days:

```powershell
python -m src.cli manage --cleanup --days-to-keep 90
```

## Environment variables

| Variable | Description |
|---|---|
| `DB_HOST` | PostgreSQL host |
| `DB_PORT` | PostgreSQL port |
| `DB_NAME` | Database name |
| `DB_USER` | Database user |
| `DB_PASSWORD` | Database password |
| `ARXIV_MAX_RESULTS` | Maximum arXiv results per request |
| `ARXIV_RATE_LIMIT` | Minimum seconds between arXiv requests |
| `EMBEDDING_MODEL` | Sentence Transformer model name or local model path |
| `EMBEDDING_BATCH_SIZE` | Batch size for embedding generation |
| `EMBEDDING_DEVICE` | Embedding device, usually `cpu` or `cuda` |
| `EMBEDDING_DIMENSION` | Vector dimension; this schema requires `384` |
| `PDF_STORAGE_PATH` | Directory containing downloaded PDFs |
| `CACHE_PATH` | Application cache directory |
| `LOG_PATH` | Application log directory |

Never commit `config/.env` or real database passwords.

## Project structure

```text
src/                 Application and CLI modules
scripts/             Database setup and verification scripts
init_scripts/        Ordered PostgreSQL and pgvector schema scripts
tests/               Unit tests
data/pdfs/           Downloaded PDF files
config/              Local environment configuration
docker-compose.yml   PostgreSQL and CLI container configuration
Dockerfile           CLI container image
DOCKER.md            Docker-specific documentation
```

## Testing

```powershell
python -m unittest discover -s tests -v
```

Docker test command:

```powershell
docker compose --env-file config/.env --profile cli run --rm --entrypoint python arxiv_app -m unittest discover -s tests -v
```

## Docker lifecycle

Stop PostgreSQL while retaining data:

```powershell
docker compose down
```

Stop PostgreSQL and permanently delete its database volume:

```powershell
docker compose down -v
```

Downloaded PDFs in `data/pdfs` remain on the host.

See [DOCKER.md](DOCKER.md) for additional Docker details.
