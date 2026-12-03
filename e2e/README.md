# Integration Test for TIDB.ai

Run `prepare-test.sh` and `start-test.sh` from this directory. Each run generates a backend signing key, a web administrator password, and a separate database password. TiDB uses socket authentication for its local root account. The backend, worker, and migrations connect as `autoflow_e2e` with privileges on the `test` database.

For a manually started stack, provision the same database account and export its password as `E2E_TIDB_PASSWORD`. Set `E2E_BACKEND_SECRET_KEY` to a fresh random signing key and `E2E_DATA_ENCRYPTION_KEY` to a separate base64-encoded 32-byte encryption key before starting the backend and worker.

The E2E Compose file contains the local HTTP and disposable TiDB settings shared by the backend and worker. If you previously customized `.env.backend` or `.env.frontend`, move those overrides to a private Compose file and export `COMPOSE_FILE=docker-compose.yml:/path/to/local-overrides.yml` before running the scripts. Keep signing keys in the process environment.

For Azure OpenAI chat verification, set the repository variable `E2E_LLM_PROVIDER` to `Azure OpenAI` and `E2E_LLM_MODEL` to the model served by the deployment. Set `E2E_AZURE_OPENAI_ENDPOINT` to the public Azure OpenAI resource origin, `E2E_AZURE_OPENAI_API_VERSION` to its supported API version and `E2E_AZURE_OPENAI_DEPLOYMENT` to the deployment name. Supply the API key through the existing `E2E_LLM_CREDENTIALS` Actions secret. Embedding and reranking use their own settings.

For a Microsoft Foundry v1 deployment, set `E2E_AZURE_OPENAI_V1_BASE_URL` to the resource URL ending in `/openai/v1/`, set `E2E_AZURE_OPENAI_DEPLOYMENT` to the deployed model's name and store the test key in the dedicated `E2E_AZURE_OPENAI_API_KEY` Actions secret. The test selects the OpenAI Like provider and sends chat requests to that deployment.

The scripts install TiUP from the checksummed GitHub release archive and use its
bundled trust root to verify components. The test profile lives under the
runner's temporary directory or the local user's cache. Set `TIUP_HOME` to
the same dedicated directory for both scripts to override the default.
