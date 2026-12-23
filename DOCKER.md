# Local Docker deployment

The app container runs one CLI command at a time; it is not a long-running web
server. PostgreSQL uses the `pgvector/pgvector:pg15` image and keeps its data
in the `postgres_data` named volume. Downloaded PDFs are stored in
`data/pdfs` on the host.

The app image uses Python 3.13 and downloads the configured
`all-MiniLM-L6-v2` model during the image build. Keep `config/.env` on the host;
it is passed to Compose at runtime and excluded from the Docker build context.
Set a strong `DB_PASSWORD` in that file before starting the services. Do not
commit the file.

From the project root:

```powershell
docker compose --env-file config/.env up -d postgres
docker compose --env-file config/.env --profile cli build arxiv_app
docker compose --env-file config/.env --profile cli run --rm --entrypoint python arxiv_app scripts/setup_db.py
docker compose --env-file config/.env --profile cli run --rm arxiv_app stats
```

On a new PostgreSQL volume, the ordered SQL files in `init_scripts` also run
automatically. `setup_db.py` is safe to rerun to apply the idempotent scripts
to an existing database.

Run other CLI commands by replacing `stats`, for example:

```powershell
docker compose --env-file config/.env --profile cli run --rm arxiv_app search --query "transformers" --mode hybrid
docker compose --env-file config/.env --profile cli run --rm arxiv_app fetch --categories cs.AI --categories cs.LG --max-papers 100
```

The database port is bound to `127.0.0.1` on the host. To stop the database
without deleting its data, run `docker compose down`. Removing the named volume
with `docker compose down -v` permanently deletes the containerized database.
