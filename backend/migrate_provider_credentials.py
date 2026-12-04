"""Validate/migrate provider credential blobs without logging their contents.

Dry-run is the default. Stop API/background workers and back up the database first.
The caller supplies the current DATA_ENCRYPTION_KEY; legacy keys are read only
from private files. All writes commit together or roll back together.
"""

import argparse
from contextlib import contextmanager
import base64
import json
import os
from pathlib import Path
import stat

from sqlalchemy import text
from sqlmodel import Session

from app.utils.aes import AESCipher, MAGIC, validate_separate_keys
from app.utils.legacy_cipher import decrypt_legacy_credentials

TABLES = ("llms", "embedding_models", "reranker_models")


@contextmanager
def open_private_file(path: Path):
    # Inspect and read the same opened file. A renamed path or symbolic link
    # cannot replace the contents between the permission check and the read.
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        raise ValueError(
            "Key files must be private regular files (chmod 600)"
        ) from None
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
            raise ValueError("Key files must be private regular files (chmod 600)")
        yield stream


def read_private_file(path: Path) -> bytes:
    with open_private_file(path) as stream:
        data = stream.read(64 * 1024 + 1)
        if len(data) > 64 * 1024:
            raise ValueError("Key file is too large")
        return data.rstrip(b"\r\n")


def migrate_connection(
    connection, current_key, *, legacy_secret=None, previous_key=None, apply=False
):
    if legacy_secret is not None:
        validate_separate_keys(current_key, legacy_secret)
    counts = {"checked": 0, "needs_migration": 0, "migrated": 0}
    for table in TABLES:
        current = AESCipher(current_key, context=f"{table}.credentials")
        previous = (
            AESCipher(previous_key, context=f"{table}.credentials")
            if previous_key
            else None
        )
        last_id = None
        lock = " FOR UPDATE" if apply and connection.dialect.name != "sqlite" else ""
        while True:
            after_last = " AND id > :last_id" if last_id is not None else ""
            rows = (
                connection.execute(
                    text(
                        f"SELECT id, credentials FROM {table} WHERE credentials IS NOT NULL"
                        f"{after_last} ORDER BY id LIMIT 100{lock}"
                    ),
                    {"last_id": last_id} if last_id is not None else {},
                )
                .mappings()
                .all()
            )
            if not rows:
                break
            for row in rows:
                last_id = row["id"]
                encrypted = bytes(row["credentials"])
                needs_migration = True
                if encrypted.startswith(MAGIC):
                    try:
                        plain = current.decrypt(encrypted)
                        needs_migration = False
                    except ValueError:
                        if previous is None:
                            raise
                        plain = previous.decrypt(encrypted)
                else:
                    if legacy_secret is None:
                        raise ValueError(
                            "A private legacy signing-key file is required"
                        )
                    plain = decrypt_legacy_credentials(encrypted, legacy_secret)
                # CFB has no authenticity guarantee. Validate the JSON structure,
                # but do not claim this can prove historical ciphertext integrity.
                value = json.loads(plain)
                if not isinstance(value, (str, dict, list, type(None))):
                    raise ValueError("Unexpected credential structure")
                counts["checked"] += 1
                if needs_migration:
                    replacement = current.encrypt(plain)
                    counts["needs_migration"] += 1
                    if apply:
                        result = connection.execute(
                            text(
                                f"UPDATE {table} SET credentials = :replacement WHERE id = :id AND credentials = :original"
                            ),
                            {
                                "replacement": replacement,
                                "id": row["id"],
                                "original": encrypted,
                            },
                        )
                        if result.rowcount != 1:
                            raise ValueError(
                                "Credentials changed concurrently; stop workers and retry"
                            )
                        counts["migrated"] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Commit all changes after validation; default is dry-run",
    )
    parser.add_argument(
        "--include-langfuse",
        action="store_true",
        help="Migrate Langfuse settings in the same transaction as provider credentials",
    )
    parser.add_argument(
        "--legacy-site-settings-file",
        type=Path,
        help="Private copy of the previous release's site settings YAML for --include-langfuse",
    )
    parser.add_argument(
        "--include-verification",
        action="store_true",
        help="Migrate chat engine verification tokens and remove credential fields from historical chat snapshots",
    )
    legacy = parser.add_mutually_exclusive_group()
    legacy.add_argument("--legacy-signing-key-file", type=Path)
    legacy.add_argument(
        "--legacy-env-file",
        type=Path,
        help="Private backup of the old .env, containing SECRET_KEY",
    )
    parser.add_argument(
        "--previous-data-key-file",
        type=Path,
        help="Private file containing the previous base64 DATA_ENCRYPTION_KEY",
    )
    args = parser.parse_args()
    if args.legacy_site_settings_file and not args.include_langfuse:
        parser.error("--legacy-site-settings-file requires --include-langfuse")
    try:
        legacy_secret = None
        if args.legacy_signing_key_file:
            legacy_secret = read_private_file(args.legacy_signing_key_file)
        elif args.legacy_env_file:
            from dotenv import dotenv_values
            from io import StringIO

            values = dotenv_values(
                stream=StringIO(read_private_file(args.legacy_env_file).decode()),
                interpolate=False,
            )
            legacy_secret = (values.get("SECRET_KEY") or "").encode()
            if len(legacy_secret) < 32:
                raise ValueError(
                    "The legacy environment backup lacks a valid signing key"
                )
        previous = (
            base64.b64decode(
                read_private_file(args.previous_data_key_file), validate=True
            )
            if args.previous_data_key_file
            else None
        )
        from app.core.config import settings
        from app.core.db import engine

        current = base64.b64decode(
            settings.DATA_ENCRYPTION_KEY.get_secret_value(), validate=True
        )
        with Session(engine) as session, session.begin():
            counts = migrate_connection(
                session.connection(),
                current,
                legacy_secret=legacy_secret,
                previous_key=previous,
                apply=args.apply,
            )
            if args.include_langfuse or args.include_verification:
                counts = {"providers": counts}
            if args.include_langfuse:
                from migrate_langfuse_credentials import (
                    LegacyTracingDestinationRequired,
                    migrate_session,
                )

                try:
                    counts["langfuse"] = migrate_session(
                        session,
                        current,
                        previous_key=previous,
                        apply=args.apply,
                        legacy_settings_file=args.legacy_site_settings_file,
                    )
                except LegacyTracingDestinationRequired as error:
                    parser.exit(1, f"{error}\n")
            if args.include_verification:
                from migrate_verification_tokens import migrate_verification

                counts["verification"] = migrate_verification(
                    session, current, previous_key=previous, apply=args.apply
                )
    except Exception as error:
        # Database/decoder errors may contain parameters or plaintext fragments.
        print(
            f"Credential migration did not complete ({type(error).__name__}); verify database state before retrying."
        )
        raise SystemExit(1) from None
    print(json.dumps({"mode": "apply" if args.apply else "dry-run", **counts}))


if __name__ == "__main__":
    main()
