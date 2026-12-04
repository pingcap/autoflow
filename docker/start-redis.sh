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
# Keep existing queue and result names so pending jobs survive an upgrade.
# Kombu also creates per-worker control/reply queues and priority queue variants.
priority_sep=$(printf '\006\026')
set -- '~default' '~evaluation' '~celery' '~celery-task-meta-*' '~celery-taskset-meta-*' \
    "~default${priority_sep}[369]" "~evaluation${priority_sep}[369]" "~celery${priority_sep}[369]" \
    '~_kombu.binding.*' '~*.celery.pidbox' "~*.celery.pidbox${priority_sep}[369]" '~celeryev.*' \
    '~unacked' '~unacked_index' '~unacked_mutex' '~af:login:*' '~af:gen:*'
{
    printf 'user default reset on #%s' "${digest%% *}"
    printf ' %s' "$@"
    printf ' %s' +ping +auth +select +multi +exec +discard +watch +unwatch \
        +get +mget +set +setex +del +exists +incr +expire +pexpire +pexpireat +pttl +time \
        +lpush +rpush +rpop +brpop +llen +lrange +sadd +srem +smembers \
        +hset +hget +hdel +zadd +zrem +zrange +zrevrangebyscore +zremrangebyscore +zcount +zcard \
        +publish +subscribe +unsubscribe +psubscribe +punsubscribe \
        +eval +evalsha '+script|load' '+script|exists'
    printf '\n'
} > "$acl_dir/users.acl"
unset REDIS_PASSWORD digest
if [ "$(id -u)" = 0 ]; then
    chown -R redis:redis "$acl_dir"
fi
# Let the image initialize the data directory and drop privileges as usual.
exec docker-entrypoint.sh redis-server --aclfile "$acl_dir/users.acl" --loglevel warning
