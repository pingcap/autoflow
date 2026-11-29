#!/bin/sh
set -eu

# Hex credentials can be used unchanged in the Celery Redis URLs.
case ${REDIS_PASSWORD:-} in
    ''|*[!0-9a-fA-F]*) echo 'Set REDIS_PASSWORD to 64 hex characters' >&2; exit 1 ;;
esac
if [ "${#REDIS_PASSWORD}" -ne 64 ]; then
    echo 'Set REDIS_PASSWORD to 64 hex characters' >&2
    exit 1
fi

umask 077
acl_dir=$(mktemp -d)
digest=$(printf '%s' "$REDIS_PASSWORD" | sha256sum)
printf 'user default on #%s ~* +@all\n' "${digest%% *}" > "$acl_dir/users.acl"
unset REDIS_PASSWORD digest
if [ "$(id -u)" = 0 ]; then
    chown -R redis:redis "$acl_dir"
fi
# Let the image initialize the data directory and drop privileges as usual.
exec docker-entrypoint.sh redis-server --aclfile "$acl_dir/users.acl" --loglevel warning
