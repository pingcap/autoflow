#!/bin/bash

set -e

source "$(dirname "$0")/utils/tiup.sh"

function prepare_tidb () {
  install_e2e_tiup || return 1
  "$tiup_binary" install "playground:$tiup_version" "tidb:$TIDB_VERSION" \
    "pd:$TIDB_VERSION" "tikv:$TIDB_VERSION" "tiflash:$TIDB_VERSION"
}

# Pull docker images
function prepare_docker_images() {
  docker compose pull frontend background backend redis static-web-server
}

prepare_tidb &
PID1=$!

prepare_docker_images &
PID2=$!

wait $PID1
wait $PID2
