"""Atomic, destination-bound Langfuse configuration with write-only credentials."""

import base64
from dataclasses import dataclass, field
import hashlib
import json
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, SecretStr
from sqlalchemy import String, cast
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, select, update

from app.core.config import settings
from app.models.site_setting import SiteSetting
from app.models.base import get_aes_key
from app.security.provider_config import endpoint_origin
from app.utils.aes import AESCipher

CONFIG_NAME = "langfuse_config_v1"
LEGACY_NAMES = {"langfuse_host", "langfuse_public_key", "langfuse_secret_key"}
DEFAULT_HOST = "https://us.cloud.langfuse.com"
PUBLIC_ORIGINS = {
    DEFAULT_HOST,
    "https://cloud.langfuse.com",
    "https://jp.cloud.langfuse.com",
    "https://hipaa.cloud.langfuse.com",
}


class LangfuseConfigurationError(ValueError):
    """Only fixed, public-safe messages belong in this exception."""


class ConfigurationConflict(LangfuseConfigurationError):
    pass


class LangfuseUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    host: str = Field(max_length=2048)
    public_key: str = Field(max_length=512)
    secret_key: SecretStr | None = Field(default=None, max_length=4096)
    clear_secret: bool = False
    revision: str = Field(min_length=1, max_length=128)


@dataclass(frozen=True)
class RuntimeConfiguration:
    host: str = DEFAULT_HOST
    public_key: str = field(default="", repr=False)
    secret_key: str = field(default="", repr=False)
    revision: str = field(default="", repr=False)

    @property
    def enabled(self):
        return bool(self.public_key and self.secret_key)


def validate_host(host):
    try:
        origin = endpoint_origin(host)
    except ValueError:
        raise LangfuseConfigurationError("Invalid Langfuse host") from None
    allowed = PUBLIC_ORIGINS | {
        endpoint_origin(item) for item in settings.LANGFUSE_ALLOWED_ORIGINS
    }
    if origin not in allowed:
        raise LangfuseConfigurationError(
            "Langfuse host must be registered by the deployment operator"
        )
    # Preserve self-hosted base paths, but never accept credentials/query/fragment.
    return host.rstrip("/")


def _context(host, public_key):
    identity = json.dumps([host, public_key], separators=(",", ":"))
    return "site-settings.langfuse.v1:" + hashlib.sha256(identity.encode()).hexdigest()


def encrypt_secret(secret, host, public_key, *, key=None):
    if not secret:
        return ""
    cipher = AESCipher(key or get_aes_key(), context=_context(host, public_key))
    return base64.b64encode(cipher.encrypt(secret)).decode()


def decrypt_secret(record, *, key=None):
    if not record["secret_ciphertext"]:
        return ""
    try:
        cipher = AESCipher(
            key or get_aes_key(),
            context=_context(record["host"], record["public_key"]),
        )
        return cipher.decrypt(
            base64.b64decode(record["secret_ciphertext"], validate=True)
        )
    except (ValueError, TypeError):
        raise LangfuseConfigurationError(
            "Langfuse credential authentication failed"
        ) from None


def snapshot(values):
    record = values.get(CONFIG_NAME)
    if record is not None:
        if (
            not isinstance(record, dict)
            or record.get("version") != 1
            or any(
                not isinstance(record.get(k), str)
                for k in ("host", "public_key", "secret_ciphertext", "revision")
            )
        ):
            raise LangfuseConfigurationError("Invalid Langfuse configuration")
        return dict(record)
    legacy = {
        "host": values.get("langfuse_host") or DEFAULT_HOST,
        "public_key": values.get("langfuse_public_key") or "",
        "legacy_secret": values.get("langfuse_secret_key") or "",
    }
    if any(not isinstance(value, str) for value in legacy.values()):
        raise LangfuseConfigurationError("Invalid legacy Langfuse configuration")
    # All current writers create a uniquely versioned record on their first edit.
    return {"version": 0, "revision": "legacy", **legacy}


def _values(session, *, lock=False):
    query = select(SiteSetting).where(
        SiteSetting.name.in_(LEGACY_NAMES | {CONFIG_NAME})
    )
    if lock:
        query = query.with_for_update()
    rows = session.exec(query.execution_options(populate_existing=True)).all()
    return {row.name: row.value for row in rows}


def has_saved_secret(session: Session) -> bool:
    # A nonempty JSON string has at least one character between its quotes.
    # Only the row ID leaves the database.
    return (
        session.exec(
            select(SiteSetting.id).where(
                SiteSetting.name == "langfuse_secret_key",
                cast(SiteSetting.value, String).like('"_%"'),
            )
        ).first()
        is not None
    )


def read_public_configuration(session: Session):
    # Project only display fields and the presence flag from the encrypted record.
    value = SiteSetting.value
    row = session.exec(
        select(
            value["host"].as_string(),
            value["public_key"].as_string(),
            value["secret_ciphertext"].as_string() != "",
            value["revision"].as_string(),
        ).where(SiteSetting.name == CONFIG_NAME)
    ).first()
    if row is None:
        legacy = dict(
            session.exec(
                select(SiteSetting.name, value).where(
                    SiteSetting.name.in_(("langfuse_host", "langfuse_public_key"))
                )
            ).all()
        )
        host = legacy.get("langfuse_host") or DEFAULT_HOST
        public_key = legacy.get("langfuse_public_key") or ""
        configured = has_saved_secret(session)
        revision = "legacy"
    else:
        host, public_key, configured, revision = row
    try:
        host = validate_host(host) if isinstance(host, str) else ""
    except LangfuseConfigurationError:
        host = ""
    return {
        "host": host,
        "public_key": public_key if isinstance(public_key, str) else "",
        "registered": bool(host),
        "configured": bool(configured),
        "revision": revision,
        "migration_required": row is None and bool(configured),
    }


def read_runtime_configuration(session: Session):
    # Chats can hold an older transaction snapshot. Observe committed replacements
    # and removals before creating each tracing client.
    with Session(session.get_bind()) as reader:
        value = reader.exec(
            select(SiteSetting.value).where(SiteSetting.name == CONFIG_NAME)
        ).first()
    if value is None:
        return RuntimeConfiguration()
    try:
        record = snapshot({CONFIG_NAME: value})
        host = validate_host(record["host"])
        secret = decrypt_secret(record)
    except LangfuseConfigurationError:
        return RuntimeConfiguration()
    return RuntimeConfiguration(host, record["public_key"], secret, record["revision"])


def save_configuration(session: Session, request: LangfuseUpdate, *, key=None):
    """Write within the caller's transaction; no network calls or internal commit."""
    values = _values(session, lock=True)
    current = snapshot(values)
    if current["revision"] != request.revision:
        raise ConfigurationConflict("Langfuse settings changed; reload before saving")
    # A revoked origin is hidden in the editor. Clearing its credential must
    # still work, and the replacement default remains disabled without a key.
    host = (
        DEFAULT_HOST
        if request.clear_secret and not request.host
        else validate_host(request.host)
    )
    secret = (
        request.secret_key.get_secret_value()
        if request.secret_key is not None
        else None
    )
    if request.clear_secret and secret is not None:
        raise LangfuseConfigurationError(
            "Choose either replacement or removal of the secret"
        )
    if secret is not None and (not secret or not request.public_key):
        raise LangfuseConfigurationError(
            "A non-empty public key and secret key are required"
        )
    changed_destination = (host, request.public_key) != (
        current["host"],
        current["public_key"],
    )
    configured = bool(current.get("secret_ciphertext") or current.get("legacy_secret"))
    if configured and secret is None and not request.clear_secret:
        if changed_destination:
            raise LangfuseConfigurationError(
                "Changing the Langfuse destination requires fresh credentials"
            )
        if current["version"] == 0:
            raise LangfuseConfigurationError(
                "Migrate or replace the legacy Langfuse credential first"
            )
    ciphertext = current.get("secret_ciphertext", "")
    if request.clear_secret:
        ciphertext = ""
    elif secret is not None:
        ciphertext = encrypt_secret(secret, host, request.public_key, key=key)
    record = {
        "version": 1,
        "revision": uuid4().hex,
        "host": host,
        "public_key": request.public_key,
        "secret_ciphertext": ciphertext,
    }
    if CONFIG_NAME in values:
        result = session.exec(
            update(SiteSetting)
            .where(
                SiteSetting.name == CONFIG_NAME,
                # Compare the explicit revision as a JSON string. TiDB compares
                # a JSON document with a bound SQL string differently from
                # SQLite; whole-document equality falsely rejects valid saves.
                SiteSetting.value["revision"].as_string() == current["revision"],
            )
            .values(value=record)
            .execution_options(synchronize_session=False)
        )
        if result.rowcount != 1:
            raise ConfigurationConflict(
                "Langfuse settings changed; reload before saving"
            )
    else:
        session.add(SiteSetting(name=CONFIG_NAME, value=record, data_type="dict"))
        try:
            session.flush()
        except IntegrityError:
            raise ConfigurationConflict(
                "Langfuse settings changed; reload before saving"
            ) from None
    # Remove the legacy plaintext in the same transaction, including fresh replacements.
    session.exec(
        update(SiteSetting)
        .where(SiteSetting.name == "langfuse_secret_key")
        .values(value="")
    )
    return read_public_configuration(session)
