"""Encrypt legacy Langfuse settings, or rotate their data-encryption key.

Stop API/worker writers and take a private database backup before --apply.
The default dry-run performs reads and in-memory validation only.
"""

import argparse
import base64
import json
from pathlib import Path

import yaml

from pydantic import SecretStr
from sqlmodel import Session

from app.security.langfuse_settings import (
    CONFIG_NAME,
    LEGACY_NAMES,
    LangfuseUpdate,
    _values,
    snapshot,
    decrypt_secret,
    encrypt_secret,
    save_configuration,
    validate_host,
)
from migrate_provider_credentials import open_private_file, read_private_file


class LegacyTracingDestinationRequired(ValueError):
    """The legacy credential has no recorded destination."""


def read_legacy_defaults(path: Path) -> dict[str, object]:
    # Old releases read all groups, and used a field's YAML default only
    # when the database did not contain a non-null value for that field.
    with open_private_file(path) as stream:
        groups = yaml.safe_load(stream)
    if not isinstance(groups, dict):
        raise ValueError("Invalid legacy site settings")
    defaults = {}
    for group in groups.values():
        if not isinstance(group, dict):
            raise ValueError("Invalid legacy site settings group")
        for name in LEGACY_NAMES.intersection(group):
            field = group[name]
            if not isinstance(field, dict) or "default" not in field:
                raise ValueError("Invalid legacy tracing field")
            defaults[name] = field["default"]
    return defaults


def migrate_session(
    session, current_key, *, previous_key=None, apply=False, legacy_settings_file=None
):
    values = _values(session, lock=apply)
    if CONFIG_NAME not in values:
        if legacy_settings_file is not None:
            for name, default in read_legacy_defaults(legacy_settings_file).items():
                if values.get(name) is None:
                    values[name] = default
        if values.get("langfuse_secret_key") and not values.get("langfuse_host"):
            raise LegacyTracingDestinationRequired(
                "Cannot confirm the old Langfuse host. Pass --legacy-site-settings-file or set a replacement credential for the confirmed host."
            )
    record = snapshot(values)
    needs_migration = False
    if record["version"] == 0:
        secret = record["legacy_secret"]
        needs_migration = bool(secret)
    else:
        try:
            secret = decrypt_secret(record, key=current_key)
        except ValueError:
            if previous_key is None:
                raise
            secret = decrypt_secret(record, key=previous_key)
            needs_migration = True
        needs_migration |= bool(values.get("langfuse_secret_key"))
    if needs_migration:
        host = validate_host(record["host"])
        if secret and not record["public_key"]:
            raise ValueError("Langfuse configuration lacks a public key")
        replacement = LangfuseUpdate(
            host=host,
            public_key=record["public_key"],
            revision=record["revision"],
            secret_key=SecretStr(secret) if secret else None,
            clear_secret=not bool(secret),
        )
        # Dry runs exercise the same field limits and cipher as a real write.
        encrypted = encrypt_secret(secret, host, record["public_key"], key=current_key)
        if (
            decrypt_secret(
                {**record, "host": host, "secret_ciphertext": encrypted},
                key=current_key,
            )
            != secret
        ):
            raise ValueError("Langfuse credential validation failed")
        if apply:
            save_configuration(session, replacement, key=current_key)
    return {
        "needs_migration": int(needs_migration),
        "migrated": int(needs_migration and apply),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--previous-data-key-file", type=Path)
    parser.add_argument(
        "--legacy-site-settings-file",
        type=Path,
        help="Private copy of the previous release's site settings YAML",
    )
    args = parser.parse_args()
    try:
        from app.core.db import engine
        from app.models.base import get_aes_key

        previous = (
            base64.b64decode(
                read_private_file(args.previous_data_key_file), validate=True
            )
            if args.previous_data_key_file
            else None
        )
        with Session(engine) as session, session.begin():
            counts = migrate_session(
                session,
                get_aes_key(),
                previous_key=previous,
                apply=args.apply,
                legacy_settings_file=args.legacy_site_settings_file,
            )
    except LegacyTracingDestinationRequired as error:
        parser.exit(1, f"{error}\n")
    except Exception as error:
        print(
            f"Langfuse migration did not complete ({type(error).__name__}); no credential values are reported."
        )
        raise SystemExit(1) from None
    print(json.dumps({"mode": "apply" if args.apply else "dry-run", **counts}))


if __name__ == "__main__":
    main()
