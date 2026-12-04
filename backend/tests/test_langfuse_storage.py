import json

from pydantic import SecretStr
import pytest
from sqlalchemy import event
from sqlmodel import Session, create_engine, select
from sqlalchemy.pool import StaticPool

from app.core.config import settings
from app.models.base import get_aes_key
from app.models.site_setting import SiteSetting
from app.security.langfuse_settings import (
    CONFIG_NAME,
    DEFAULT_HOST,
    ConfigurationConflict,
    LangfuseConfigurationError,
    LangfuseUpdate,
    read_public_configuration,
    read_runtime_configuration,
    save_configuration,
)
from migrate_langfuse_credentials import migrate_session

CANARY = "langfuse-private-fixture-canary"


@pytest.fixture
def database():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    from app.models import StaffActionLog

    SiteSetting.__table__.create(engine)
    StaffActionLog.__table__.create(engine)
    yield engine
    engine.dispose()


def replacement(session, *, secret=CANARY, **changes):
    view = read_public_configuration(session)
    return LangfuseUpdate(
        **{
            **{
                "host": view["host"],
                "public_key": "pk-fixture",
                "revision": view["revision"],
                "secret_key": SecretStr(secret) if secret is not None else None,
            },
            **changes,
        }
    )


def legacy(session):
    for name, value in [
        ("langfuse_host", DEFAULT_HOST),
        ("langfuse_public_key", "pk-fixture"),
        ("langfuse_secret_key", CANARY),
    ]:
        session.add(SiteSetting(name=name, value=value, data_type="str"))
    session.commit()


def test_ciphertext_and_public_views_do_not_return_secret(database):
    with Session(database) as session:
        result = save_configuration(session, replacement(session))
        session.commit()
        stored = session.exec(
            select(SiteSetting.value).where(SiteSetting.name == CONFIG_NAME)
        ).one()
        assert CANARY not in json.dumps(stored)
        assert CANARY not in json.dumps(result)
        assert read_public_configuration(session)["configured"]
        runtime = read_runtime_configuration(session)
        assert runtime.secret_key == CANARY and runtime.enabled
        assert CANARY not in repr(runtime)


def test_destination_changes_require_fresh_credentials_and_stale_edit_is_rejected(
    database, monkeypatch
):
    monkeypatch.setattr(
        settings, "LANGFUSE_ALLOWED_ORIGINS", ["https://langfuse.example.test"]
    )
    with Session(database) as session:
        initial = save_configuration(session, replacement(session))
        session.commit()
        with pytest.raises(LangfuseConfigurationError, match="fresh credentials"):
            save_configuration(
                session,
                replacement(session, secret=None, host="https://langfuse.example.test"),
            )
        session.rollback()
        stale = replacement(session, secret=None, revision=initial["revision"])
        changed = save_configuration(
            session,
            replacement(
                session,
                secret="replacement-secret",
                host="https://langfuse.example.test",
            ),
        )
        session.commit()
        with pytest.raises(ConfigurationConflict):
            save_configuration(session, stale)
        session.rollback()
        assert read_public_configuration(session) == changed
        assert read_runtime_configuration(session).secret_key == "replacement-secret"


@pytest.mark.parametrize(
    "field,value",
    [("host", "https://cloud.langfuse.com"), ("public_key", "different-project")],
)
def test_ciphertext_authenticates_destination(database, field, value):
    with Session(database) as session:
        save_configuration(session, replacement(session))
        session.commit()
        row = session.exec(
            select(SiteSetting).where(SiteSetting.name == CONFIG_NAME)
        ).one()
        row.value = {**row.value, field: value}
        session.add(row)
        session.commit()
        assert not read_runtime_configuration(session).enabled


def test_migration_is_read_only_by_default_atomic_idempotent_and_supports_rotation(
    database,
):
    with Session(database) as session:
        legacy(session)
        assert read_public_configuration(session)["migration_required"]
        assert not read_runtime_configuration(session).enabled
        statements = []

        def record(_conn, _cursor, statement, *_args):
            statements.append(statement)

        event.listen(database, "before_cursor_execute", record)
        assert migrate_session(session, get_aes_key()) == {
            "needs_migration": 1,
            "migrated": 0,
        }
        event.remove(database, "before_cursor_execute", record)
        assert all(
            statement.lstrip().upper().startswith("SELECT") for statement in statements
        )
        migrate_session(session, get_aes_key(), apply=True)
        session.rollback()
        assert (
            session.exec(
                select(SiteSetting.value).where(
                    SiteSetting.name == "langfuse_secret_key"
                )
            ).one()
            == CANARY
        )
        assert (
            session.exec(
                select(SiteSetting).where(SiteSetting.name == CONFIG_NAME)
            ).first()
            is None
        )
        migrate_session(session, get_aes_key(), apply=True)
        session.commit()
        assert (
            session.exec(
                select(SiteSetting.value).where(
                    SiteSetting.name == "langfuse_secret_key"
                )
            ).one()
            == ""
        )
        assert read_runtime_configuration(session).secret_key == CANARY
        assert migrate_session(session, get_aes_key(), apply=True)["migrated"] == 0
        old_key = get_aes_key()
        new_key = b"n" * 32
        assert (
            migrate_session(session, new_key, previous_key=old_key, apply=True)[
                "migrated"
            ]
            == 1
        )
        session.commit()
        from app.security.langfuse_settings import decrypt_secret

        row = session.exec(
            select(SiteSetting).where(SiteSetting.name == CONFIG_NAME)
        ).one()
        assert decrypt_secret(row.value, key=new_key) == CANARY
        with pytest.raises(LangfuseConfigurationError):
            decrypt_secret(row.value, key=old_key)


@pytest.mark.parametrize("apply", [False, True])
def test_oversize_legacy_secret_fails_preflight_and_preserves_source(database, apply):
    from pydantic import ValidationError

    with Session(database) as session:
        legacy(session)
        row = session.exec(
            select(SiteSetting).where(SiteSetting.name == "langfuse_secret_key")
        ).one()
        row.value = "s" * 4097
        session.add(row)
        session.commit()
        with pytest.raises(ValidationError):
            migrate_session(session, get_aes_key(), apply=apply)
        session.rollback()
        assert read_public_configuration(session)["migration_required"]
        assert session.get(SiteSetting, row.id).value == "s" * 4097
