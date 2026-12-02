# Backend of tidb.ai


## Development

### Install dependencies

The backend requires Python 3.11 or later.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/)
2. Use `uv` to install dependencies

```bash
uv sync
```

### Prepare environment

```
cp .env.example .env
```

Edit `.env` to set environment variables. For local HTTP development, set `ENVIRONMENT=local`. To serve Swagger UI, ReDoc, and the OpenAPI schema, set `ENABLE_API_DOCS=true` and restart the backend. Anyone who can reach the backend can read those pages while enabled.


Configure independent `SECRET_KEY` and base64 `DATA_ENCRYPTION_KEY` values in the
private environment file. Existing deployments must follow
[the security migration instructions](SECURITY_MIGRATION.md) before upgrading.

### Run migrations

```bash
make migrate
```

### Run development server

```bash
uv run python main.py runserver
```