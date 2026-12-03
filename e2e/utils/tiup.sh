# shellcheck shell=bash
# Shared by E2E preparation and the cluster lifecycle.
tiup_version=v1.17.1
TIDB_VERSION=v8.5.0
export TIUP_HOME="${TIUP_HOME:-${RUNNER_TEMP:-$HOME/.cache}/autoflow-e2e-tiup}"
tiup_binary="$TIUP_HOME/bin/tiup"
export PATH="$TIUP_HOME/bin:$PATH"

install_e2e_tiup() (
  set -eu
  case "$(uname -s)" in
    Linux) os=linux ;;
    Darwin) os=darwin ;;
    *) echo 'Unsupported TiUP operating system' >&2; exit 1 ;;
  esac
  case "$(uname -m)" in
    x86_64|amd64) arch=amd64 ;;
    arm64|aarch64) arch=arm64 ;;
    *) echo 'Unsupported TiUP architecture' >&2; exit 1 ;;
  esac
  # Digests published on the pingcap/tiup v1.17.1 GitHub release.
  case "$os-$arch" in
    linux-amd64) digest=0b09de9892a19798115f45356a379891e85a950fa86008f8e4b0cf7257766d32 ;;
    linux-arm64) digest=2313f9407dd055c039eb4f2caa8463c84c462e6a4011303f68f28ddd4b0c7cb3 ;;
    darwin-amd64) digest=c8407b1251d4251938f2bf62e41ecc3fd7ba6f9b6f0dea5c1bc26e4c5c47e187 ;;
    darwin-arm64) digest=564d7ffde09aa7ee3bfd71bd7cd97c52a0a926482d4fb0465707d625184bb5a9 ;;
  esac

  staging=$(mktemp -d) || exit 1
  trap 'rm -rf -- "$staging"' EXIT
  cd "$staging" || exit 1
  archive="tiup-$tiup_version-$os-$arch.tar.gz"
  curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
    "https://github.com/pingcap/tiup/releases/download/$tiup_version/$archive" -o "$archive" || exit 1
  if command -v sha256sum >/dev/null; then
    printf '%s  %s\n' "$digest" "$archive" | sha256sum -c - || exit 1
  else
    printf '%s  %s\n' "$digest" "$archive" | shasum -a 256 -c - || exit 1
  fi
  tar -xzf "$archive" bin/tiup bin/root.json || exit 1
  mkdir -p "$TIUP_HOME/bin" || exit 1
  install -m 644 bin/root.json "$TIUP_HOME/bin/root.json" || exit 1
  install -m 755 bin/tiup "$tiup_binary"
)
