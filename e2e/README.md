# Integration Test for TIDB.ai

Run `prepare-test.sh` and `start-test.sh` from this directory. Each run generates a backend signing key, a web administrator password, and a separate database password. TiDB uses socket authentication for its local root account. The backend, worker, and migrations connect as `autoflow_e2e` with privileges on the `test` database.

For a manually started stack, provision the same database account and export its password as `E2E_TIDB_PASSWORD`. Set `E2E_BACKEND_SECRET_KEY` to a fresh random signing key before starting the backend and worker.

The E2E Compose file contains the local HTTP and disposable TiDB settings shared by the backend and worker. If you previously customized `.env.backend` or `.env.frontend`, move those overrides to a private Compose file and export `COMPOSE_FILE=docker-compose.yml:/path/to/local-overrides.yml` before running the scripts. Keep signing keys in the process environment.
