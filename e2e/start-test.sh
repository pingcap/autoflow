#!/bin/bash

set -e
set -o pipefail
umask 077

E2E_PROVIDER_ALLOWED_ORIGINS=$(node utils/azure-chat-config.cjs)
export E2E_PROVIDER_ALLOWED_ORIGINS

# Use separate, ephemeral signing and encryption keys for each isolated run.
E2E_BACKEND_SECRET_KEY=$(openssl rand -hex 32)
E2E_DATA_ENCRYPTION_KEY=$(openssl rand -base64 32)
E2E_TIDB_PASSWORD=$(openssl rand -hex 32)
export E2E_BACKEND_SECRET_KEY E2E_DATA_ENCRYPTION_KEY E2E_TIDB_PASSWORD

# Formats
NO_FORMAT="\033[0m"
F_BOLD="\033[1m"
F_UNDERLINED="\033[4m"
C_AQUA="\033[38;5;14m"
TAG="${F_BOLD}${F_UNDERLINED}${C_AQUA}[TiDB.AI Integration Test]${NO_FORMAT}"

source "$(dirname "$0")/utils/tiup.sh"

echo -e "$TAG Creating temp dir"
# The test suite also exercises tagged images from before the unprivileged runtime.
backend_image="tidbai/backend:${E2E_DOCKER_TAG_BACKEND}"
docker image inspect --format '{{.Id}}' "$backend_image" >/dev/null 2>&1 || docker compose pull backend
port=$(docker image inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$backend_image" | sed -n 's/^AUTOFLOW_PORT=//p')
export E2E_BACKEND_PORT="${port:-80}"
export E2E_DATA_STORAGE_DIR=e2e-storage
E2E_STORAGE_VOLUME="tidbai-e2e-storage-$(openssl rand -hex 16)"
export E2E_STORAGE_VOLUME
export E2E_DATA_REDIS_DIR=$(mktemp -d "${TMPDIR:-/tmp/}"/tidbai-redis.XXXXXXXX | sed 's#//#/#g')
echo E2E_DOCKER_TAG_FRONTEND: ${E2E_DOCKER_TAG_FRONTEND}
echo E2E_DOCKER_TAG_BACKEND: ${E2E_DOCKER_TAG_BACKEND}
echo E2E_DATA_REDIS_DIR: ${E2E_DATA_REDIS_DIR}

echo -e "$TAG Starting TiDB"

CLUSTER_TAG=e2e_$(xxd -l4 -ps /dev/urandom)

TIDB_PID=
tidb_config_dir=

# Cleanups
function clean_up {
  ARG=$?
  echo -e "$TAG Cleaning up..."
  if [ -n "$tidb_config_dir" ]; then
    rm -rf -- "$tidb_config_dir"
  fi

  # Stop dockers
  echo -e "$TAG Shutdown dockers..."
  docker compose down frontend background backend redis static-web-server || ARG=1
  if docker volume inspect "$E2E_STORAGE_VOLUME" >/dev/null 2>&1; then
    docker volume rm "$E2E_STORAGE_VOLUME" >/dev/null || ARG=1
  fi

  # Stop tiup playground and cleanup data
  echo -e "$TAG Stopping tiup playground cluster..."
  echo -e "$TAG Wait until TiDB down..."
  if [ -n "$TIDB_PID" ]; then
    kill "$TIDB_PID" 2>/dev/null || true
    wait "$TIDB_PID" || true
    "$tiup_binary" clean "$CLUSTER_TAG" || ARG=1
  fi

  rm -f .credentials bootstrap.stdout

  # Remove temp dirs
  echo -e "$TAG Cleaning temp data dirs"
  rm -rf -- "${E2E_DATA_REDIS_DIR}" 2>/dev/null || true

  exit $ARG
}

trap clean_up EXIT

tidb_config_dir=$(mktemp -d "${TMPDIR:-/tmp}/autoflow-tidb.XXXXXXXX")
python3 configure-tidb.py "$tidb_config_dir"

echo -e "$TAG Create tiup playground cluster..."
"$tiup_binary" "playground:$tiup_version" "$TIDB_VERSION" --tag ${CLUSTER_TAG} --without-monitor \
  --db 1 --pd 1 --tiflash 1 --kv 1 \
  --db.config "$tidb_config_dir/tidb.toml" --db.host 0.0.0.0 --pd.host 127.0.0.1 &
TIDB_PID=$!
echo -e "$TAG Wait until TiDB ready..."
while ! "$tiup_binary" "playground:$tiup_version" display ${CLUSTER_TAG} >/dev/null 2>/dev/null
do
  kill -0 "$TIDB_PID" 2>/dev/null || { echo "TiUP exited during startup" >&2; exit 1; }
  sleep 1
done

echo -e "$TAG Execute migrations"
docker compose run --rm backend /bin/sh -c "alembic upgrade head"

echo -e "$TAG Execute bootstrap"
admin_password=$(openssl rand -hex 32)
# Tagged backend images also expose bootstrap(), including images with the older CLI.
# Those older images print the supplied password to stdout.
printf '%s\n' "$admin_password" | docker compose run --rm -T backend python -c '
import asyncio, sys
from bootstrap import bootstrap
asyncio.run(bootstrap(email="admin@example.com", password=sys.stdin.readline().rstrip("\r\n")))
' >/dev/null

echo -e "$TAG Start components"
docker compose up -d redis frontend backend background static-web-server

echo -e "$TAG Wait until tidb.ai frontend ready..."
while ! curl http://127.0.0.1:3000 > /dev/null 2>/dev/null
do
  sleep 1
done

echo -e "$TAG Wait until tidb.ai backend ready..."
while ! curl http://127.0.0.1:5001 > /dev/null 2>/dev/null
do
  sleep 1
done

if USERNAME=admin@example.com PASSWORD="$admin_password" npx playwright test ${PLAYWRIGHT_ARGS}; then
  :
else
  e2e_test_status=$?
  docker compose logs --no-color --tail 1000 backend 2>/dev/null | python3 safe-model-diagnostics.py
  exit "$e2e_test_status"
fi

if [ ! "${CI}" ]; then
  npx playwright show-report
fi
