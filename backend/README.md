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


### Run migrations

```bash
make migrate
```

### Run development server

```bash
uv run python main.py runserver
```