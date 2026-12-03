# Integration Test for TIDB.ai

Run `prepare-test.sh` and `start-test.sh` from this directory. The start script generates a fresh backend key and administrator password for the isolated test database. For a manually started E2E stack, set `E2E_BACKEND_SECRET_KEY` to a fresh random key before starting the backend and worker.

The E2E Compose file contains the local HTTP and disposable TiDB settings shared by the backend and worker. If you previously customized `.env.backend` or `.env.frontend`, move those overrides to a private Compose file and export `COMPOSE_FILE=docker-compose.yml:/path/to/local-overrides.yml` before running the scripts. Keep signing keys in the process environment.
