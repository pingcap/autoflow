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

### API key management

Sign in with an active, verified administrator account to create, list or revoke your API keys at `/api/v1/api-keys`. These operations require the login session cookie. The creation response returns the new key once.

### External chat streams

An external engine supplies answer text and an optional StackVM task UUID. Autoflow
encodes the answer with its own chat protocol and creates the chat, message,
source and completion records itself. Raw tool arguments, results and VM debug
annotations stay with the external engine. The existing task link is available
under the chat's source visibility policy.

Use a directly reachable engine URL that returns an uncompressed stream. The
client allows 10 seconds to connect, 15 seconds of network inactivity, and 120
seconds total. The request is limited to 2 MiB and the response to 4 MiB, with
at most 16,384 frames of up to 64 KiB each. Redirects are rejected.


### Local CSV evaluations

Run each dataset evaluation in its own working directory. The CLI writes the
checkpoint, failure index and results with owner-only permissions. A checkpoint
and completed result contain the dataset and model answers. The failure index
stores query fingerprints for resuming a run. Existing failure files with a
query column are accepted and are converted the next time a failure is saved.
Apply the dataset's access and retention policy to earlier files and backups.
