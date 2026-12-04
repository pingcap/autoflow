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

### Administrator file uploads

The upload endpoint accepts up to 16 files and 50 MiB of multipart data per request, including the multipart headers and delimiters. Set `UPLOAD_MAX_FILES` and `UPLOAD_MAX_REQUEST_BYTES` on the backend to adjust these limits. The existing `max_upload_file_size` site setting still applies to each file. Send larger batches in separate requests.

### Sentry diagnostics

When `SENTRY_DSN` is configured outside local development, error reports preserve exception types and code locations. Transactions preserve registered route templates and timing. Both server entry points omit request bodies, log messages, attachments, local variables and span descriptions from outgoing events. Trace sampling uses `SENTRY_TRACES_SAMPLE_RATE`. Runtime profiling is disabled because profiles use a separate transfer format. Previously collected data follows the Sentry project's access and retention settings.

### Run migrations

```bash
make migrate
```

### Review historical guest chat visibility

Revision `8093333c0d87` introduced chat visibility. Its original implementation
made all pre-existing guest chats public. Upgrades that first cross that revision
with this release give existing chats private visibility. Alembic skips revisions
already recorded on a deployment.

For an already-upgraded database, count the guest chats that currently have public
links with this read-only query:

```sql
SELECT COUNT(*) FROM chats WHERE user_id IS NULL AND visibility = 1;
```

That count includes intentional shares. The chats table has no record of who
published a link. Review the IDs against a pre-upgrade backup and subsequent
sharing records. Where provenance is unavailable, have the data owner decide
which links to withdraw. Keep the resulting list in a restricted file with one
chat UUID per line. From the backend directory, preview its effect:

```bash
uv run python repair_chat_visibility.py reviewed-chat-ids.txt
```

Before applying, take a backup and drain chat traffic and writers so that sharing
decisions cannot change during the repair. Run the command with `--apply` and
then preview the same file again. The final count should be zero. If interrupted,
rerun with the same file before reopening traffic. The command changes only the
visibility of selected public guest chats. A rollback to an older application
keeps these chats private.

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


### Evaluation worker deployment

Drain evaluation workers before upgrading the database to revision
`81c0674ecf1a`, then restart them on the matching application version.
The worker claims each queued item before calling a model and checks the claim
before retrying, scoring, or publishing. Cancelling a task preserves finished
items. A request already sent to a provider can finish after cancellation.

If the broker redelivers a claimed job after losing its acknowledgement, the
worker marks that interrupted item as failed. Starting a new evaluation is an
explicit decision to make another provider call. Drain workers before rolling
back the schema as well.

### Account credential changes

For deployment, upgrade the database with Alembic, then replace all API
instances. Wait for the new instances to serve all authentication traffic
before relying on password resets to sign people out. The version columns preserve existing credentials. The separate scoped-key
migration deactivates legacy API keys. See SECURITY_MIGRATION.md for the full rollout.

Resetting a password through the bootstrap command or the user manager signs
that account out and deactivates its API keys. Updating its email, verification
status, active status or administrator flag also retires its credentials.
Issue replacement API keys after signing in again. A routine password hash
upgrade during a successful login preserves the account's credentials.

Drain authentication traffic before downgrading. The downgrade removes stale
sessions and deactivates keys from older account versions before removing the
version columns.

### Erasing retained uploads

Apply the Alembic migration before replacing the workers. Retiring the last
membership of a file data source queues its owner's upload IDs
when the source itself is purged. Shared sources stay in use. To inspect the
queue, run `python purge_uploads.py --queued`. Use `--after-id ID` to read the
next page. To check a historical upload or an evaluation CSV, pass its upload
ID directly. A successful evaluation import copies CSV data into the dataset
and queues the original upload in the same transaction.

For physical erasure, drain all API instances and workers that write or read
this database and upload volume. Mount the same upload volume in the maintenance
process. Run `python purge_uploads.py ID` to review references, then run
`python purge_uploads.py --apply ID` for the selected IDs. An upload referenced
by a remaining file source or document stays in place. If the operation is
interrupted, rerun the same command before restarting traffic. The database
retains unfinished unlink work. Copies in backups follow the deployment's
backup retention policy. Before a downgrade, export candidate IDs with the
queued report and finish any committed file unlinks.

### Upgrading login session storage

Drain all backend processes that access the sessions table before running
`alembic upgrade head`. The migration changes the primary key column and hashes
existing session tokens inside TiDB in batches of 1,000. If interrupted, rerun
the upgrade before starting the new backend. Existing cookies keep their
original expiry and work with the updated backend. New logins store a SHA-256
digest of the randomly generated cookie value.

To roll back to a version that stores raw session tokens, drain the backend and
invalidate all login sessions first. The downgrade refuses to proceed while
sessions exist. Users must sign in again after that rollback. Backups from
before the upgrade remain subject to the deployment's retention policy.
