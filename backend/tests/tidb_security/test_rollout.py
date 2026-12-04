"""Upgrade populated tables from the observed production schema, using fake data."""

import asyncio
import base64
from datetime import UTC, datetime
import hashlib
import json
import os
import subprocess
import sys
from uuid import uuid4

import pytest
from sqlalchemy import MetaData, Table, text
from sqlalchemy.ext.asyncio import create_async_engine
from fastapi_users_db_sqlmodel.access_token import SQLModelAccessTokenDatabaseAsync
from sqlmodel.ext.asyncio.session import AsyncSession
from sqlmodel import Session

from app.auth.db import RevokingUserDatabase
from app.auth.users import UserManager, get_database_strategy
from app.models import User, UserSession
from app.models.base import get_aes_key
from app.security.langfuse_settings import read_runtime_configuration
from app.utils.aes import AESCipher, MAGIC
from tests.security.test_credential_encryption import legacy_encrypt


def migrate(database, direction, revision):
    subprocess.run(
        [sys.executable, "-m", "alembic", direction, revision],
        env=dict(os.environ, TIDB_DATABASE=database.url.database),
        check=True,
        timeout=60,
    )


def migrate_credentials(database, *args, data_key, expected_exit=0):
    result = subprocess.run(
        [
            sys.executable,
            "migrate_provider_credentials.py",
            "--include-langfuse",
            "--include-verification",
            *args,
        ],
        env=dict(
            os.environ,
            TIDB_DATABASE=database.url.database,
            DATA_ENCRYPTION_KEY=base64.b64encode(data_key).decode(),
        ),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == expected_exit, result.stdout
    if expected_exit:
        assert "migration did not complete" in result.stdout
    else:
        return json.loads(result.stdout)


@pytest.mark.parametrize("database", ["41c3de805729"], indirect=True)
def test_session_digest_upgrade_resumes_after_an_interrupted_batch(database):
    owner = uuid4().hex
    bearers = [f"fixture-session-{i:04d}" for i in range(1003)]
    issued = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    with database.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO users (id, email, hashed_password, is_active, is_superuser, is_verified, auth_version) "
                "VALUES (:id, 'sessions@example.test', 'fixture', true, false, true, 4)"
            ),
            {"id": owner},
        )
        conn.execute(
            text(
                "INSERT INTO user_sessions (token, user_id, created_at, auth_version) "
                "VALUES (:token, :owner, :issued, 4)"
            ),
            [{"token": token, "owner": owner, "issued": issued} for token in bearers],
        )
    with database.begin() as conn:
        conn.execute(
            text(
                "ALTER TABLE user_sessions CHANGE token token_digest VARCHAR(64) NOT NULL"
            )
        )
        conn.execute(
            text(
                "UPDATE user_sessions SET token_digest = SHA2(token_digest, 256) "
                "WHERE token_digest = :first"
            ),
            {"first": bearers[0]},
        )
    migrate(database, "upgrade", "head")
    with database.connect() as conn:
        stored = set(
            conn.execute(text("SELECT token_digest FROM user_sessions")).scalars()
        )
        assert stored == {
            hashlib.sha256(token.encode()).hexdigest() for token in bearers
        }
        assert conn.execute(
            text(
                "SELECT COUNT(*) FROM user_sessions WHERE user_id = :owner "
                "AND created_at = :issued AND auth_version = 4"
            ),
            {"owner": owner, "issued": issued},
        ).scalar_one() == len(bearers)

    async def use_migrated_sessions():
        async_engine = create_async_engine(database.url.set(drivername="mysql+asyncmy"))
        try:
            async with AsyncSession(async_engine, expire_on_commit=False) as session:
                strategy = get_database_strategy(
                    SQLModelAccessTokenDatabaseAsync(session, UserSession)
                )
                manager = UserManager(RevokingUserDatabase(session, User))
                user = await strategy.read_token(bearers[0], manager)
                assert user is not None and user.id.hex == owner
                await strategy.destroy_token(bearers[0], user)
                assert await strategy.read_token(bearers[0], manager) is None
                assert (await strategy.read_token(bearers[-1], manager)).id == user.id
        finally:
            await async_engine.dispose()

    asyncio.run(use_migrated_sessions())


@pytest.mark.parametrize("database", ["3750ac81e4d9", "6a3af782e0b1"], indirect=True)
def test_existing_session_digest_survives_join_and_return(database):
    owner = uuid4().hex
    digest = hashlib.sha256(b"existing-session-fixture").hexdigest()
    with database.begin() as conn:
        previous = conn.execute(
            text("SELECT version_num FROM alembic_version")
        ).scalar_one()
        conn.execute(
            text(
                "INSERT INTO users (id, email, hashed_password, is_active, is_superuser, is_verified, auth_version) "
                "VALUES (:id, 'joined@example.test', 'fixture', true, false, true, 1)"
            ),
            {"id": owner},
        )
        conn.execute(
            text(
                "INSERT INTO user_sessions (token_digest, user_id, auth_version) "
                "VALUES (:digest, :owner, 1)"
            ),
            {"digest": digest, "owner": owner},
        )

    for direction, revision in (
        ("upgrade", "head"),
        ("downgrade", previous),
        ("upgrade", "head"),
    ):
        migrate(database, direction, revision)
        with database.connect() as conn:
            row = conn.execute(
                text("SELECT token_digest, user_id, auth_version FROM user_sessions")
            ).one()
            assert tuple(row) == (digest, owner, 1)


@pytest.mark.parametrize("database", ["04947f9684ab", "14daa70dce43"], indirect=True)
def test_populated_production_revision_upgrade_and_safe_schema_rollback(
    database, tmp_path
):
    metadata = MetaData()
    tables = {
        name: Table(name, metadata, autoload_with=database)
        for name in (
            "llms",
            "embedding_models",
            "reranker_models",
            "users",
            "user_sessions",
            "api_keys",
            "chat_engines",
            "chats",
            "site_settings",
            "staff_action_logs",
        )
    }
    owner, guest_chat, own_chat = (uuid4().hex for _ in range(3))
    legacy_key = os.urandom(32).hex().encode()
    legacy_file = tmp_path / "legacy-signing-key"
    legacy_file.touch(mode=0o600)
    legacy_file.write_bytes(legacy_key)
    legacy_args = ("--legacy-signing-key-file", str(legacy_file))
    previous_key = os.urandom(32)
    current_key = get_aes_key()
    providers = ("llms", "embedding_models", "reranker_models")
    model_ids = {"llms": 1, "embedding_models": 0, "reranker_models": -1}
    original = {}
    verifier = {
        "post_verification_url": "https://verify.example.test/check",
        "post_verification_token": uuid4().hex,
    }
    with database.begin() as connection:
        # Preserve an explicitly assigned zero when importing older catalog rows.
        sql_mode = connection.scalar(text("SELECT @@SESSION.sql_mode"))
        connection.execute(
            text("SET SESSION sql_mode = :mode"),
            {"mode": ",".join(filter(None, (sql_mode, "NO_AUTO_VALUE_ON_ZERO")))},
        )
        for name in providers:
            original[name] = legacy_encrypt({"api_key": "fixture-" + name}, legacy_key)
            extra = {"vector_dimension": 3} if name == "embedding_models" else {}
            if name == "reranker_models":
                extra["top_n"] = 10
            connection.execute(
                tables[name]
                .insert()
                .values(
                    id=model_ids[name],
                    name="legacy fixture",
                    provider="openai",
                    model="fixture",
                    config={},
                    credentials=original[name],
                    is_default=True,
                    **extra,
                )
            )
            assert connection.scalar(text(f"SELECT id FROM {name}")) == model_ids[name]
        connection.execute(text("SET SESSION sql_mode = :mode"), {"mode": sql_mode})
        connection.execute(
            tables["users"]
            .insert()
            .values(
                id=owner,
                email="rollout@example.test",
                hashed_password="fixture",
                is_active=True,
                is_superuser=False,
                is_verified=True,
            )
        )
        connection.execute(
            tables["user_sessions"]
            .insert()
            .values(
                token="fixture-existing-session",
                user_id=owner,
            )
        )
        connection.execute(
            tables["api_keys"]
            .insert()
            .values(
                id=1,
                user_id=owner,
                description="legacy key",
                api_key_display="fixture",
                hashed_secret="fixture-secret-hash",
                is_active=True,
            )
        )
        connection.execute(
            tables["chat_engines"]
            .insert()
            .values(
                id=1,
                name="fixture",
                llm_id=1,
                engine_options=verifier,
                is_default=True,
                is_public=True,
            )
        )
        for chat_id, user in [(guest_chat, None), (own_chat, owner)]:
            connection.execute(
                tables["chats"]
                .insert()
                .values(
                    id=chat_id,
                    title="preserve this conversation",
                    engine_id=1,
                    engine_options={**verifier, "hide_sources": True},
                    user_id=user,
                    browser_id="legacy-browser",
                    visibility=1,
                )
            )
        for name, value in [
            ("langfuse_host", "https://cloud.langfuse.com"),
            ("langfuse_public_key", ""),
            ("langfuse_secret_key", "legacy-fixture"),
        ]:
            connection.execute(
                tables["site_settings"]
                .insert()
                .values(
                    name=name,
                    value=value,
                    data_type="str",
                )
            )
        connection.execute(
            tables["staff_action_logs"]
            .insert()
            .values(
                id=1,
                action="update",
                target_type="llm",
                target_id=1,
                before={},
                after={},
            )
        )

    # Langfuse has a secret but no public key. Failure in this second store must
    # roll back even the first provider row and leave the legacy settings intact.
    migrate_credentials(
        database, *legacy_args, "--apply", data_key=previous_key, expected_exit=1
    )
    site = tables["site_settings"]
    with database.begin() as connection:
        for name in providers:
            assert (
                connection.execute(text(f"SELECT credentials FROM {name}")).scalar_one()
                == original[name]
            )
        assert (
            connection.execute(
                site.select().where(site.c.name == "langfuse_secret_key")
            )
            .one()
            .value
            == "legacy-fixture"
        )
        assert (
            connection.execute(
                site.select().where(site.c.name == "langfuse_config_v1")
            ).first()
            is None
        )
        connection.execute(
            site.update()
            .where(site.c.name == "langfuse_public_key")
            .values(value="pk-fixture")
        )

    def check_migration(args, key, snapshots):
        counts = migrate_credentials(database, *args, data_key=key)
        assert counts == {
            "mode": "dry-run",
            "providers": {"checked": 3, "needs_migration": 3, "migrated": 0},
            "langfuse": {"needs_migration": 1, "migrated": 0},
            "verification": {
                "checked": 1,
                "needs_migration": 1,
                "migrated": 0,
                "snapshots_to_clean": snapshots,
                "snapshots_cleaned": 0,
            },
        }
        applied = migrate_credentials(database, *args, "--apply", data_key=key)
        assert (
            applied["providers"]["migrated"] == 3
            and applied["langfuse"]["migrated"] == 1
            and applied["verification"]["migrated"] == 1
            and applied["verification"]["snapshots_cleaned"] == snapshots
        )

    check_migration(legacy_args, previous_key, 2)
    previous_file = tmp_path / "previous-data-key"
    previous_file.touch(mode=0o600)
    previous_file.write_bytes(base64.b64encode(previous_key))
    check_migration(("--previous-data-key-file", str(previous_file)), current_key, 0)

    migrate(database, "upgrade", "head")
    with database.connect() as connection:
        assert (
            connection.execute(text("SELECT auth_version FROM users")).scalar_one() == 0
        )
        assert not connection.execute(
            text("SELECT is_active FROM api_keys")
        ).scalar_one()
        assert (
            connection.execute(
                text("SELECT token_digest FROM user_sessions")
            ).scalar_one()
            == hashlib.sha256(b"fixture-existing-session").hexdigest()
        )
        visibility = dict(
            connection.execute(text("SELECT id, visibility FROM chats")).all()
        )
        assert visibility == {guest_chat: 0, own_chat: 1}
        assert (
            connection.execute(
                text("SELECT actor_id FROM staff_action_logs")
            ).scalar_one()
            is None
        )
        for name in providers:
            encrypted = connection.execute(
                text(f"SELECT credentials FROM {name}")
            ).scalar_one()
            assert encrypted.startswith(MAGIC)
            assert json.loads(
                AESCipher(current_key, context=f"{name}.credentials").decrypt(encrypted)
            ) == {
                "api_key": "fixture-" + name,
            }
    with Session(database) as session:
        assert read_runtime_configuration(session).secret_key == "legacy-fixture"
        from app.security.verification_credentials import open_options

        stored = (
            session.connection()
            .execute(tables["chat_engines"].select())
            .one()
            .engine_options
        )
        assert verifier["post_verification_token"] not in json.dumps(stored)
        assert open_options(1, stored, key=current_key) == verifier
        snapshots = session.connection().execute(tables["chats"].select()).all()
        assert all(
            row.engine_options
            == {
                "post_verification_url": verifier["post_verification_url"],
                "hide_sources": True,
            }
            for row in snapshots
        )

    # Schema rollback cannot reactivate unrestricted keys or republish guests.
    # Credential ciphertext still requires the documented matching data/key
    # restore before running an old application; downgrade does not decrypt it.
    with pytest.raises(subprocess.CalledProcessError):
        migrate(database, "downgrade", "41c3de805729")
    with database.begin() as connection:
        assert (
            connection.execute(text("SELECT COUNT(*) FROM user_sessions")).scalar_one()
            == 1
        )
        connection.execute(text("DELETE FROM user_sessions"))
    migrate(database, "downgrade", "04947f9684ab")
    with database.connect() as connection:
        assert not connection.execute(
            text("SELECT is_active FROM api_keys")
        ).scalar_one()
        assert (
            connection.execute(text("SELECT COUNT(*) FROM user_sessions")).scalar_one()
            == 0
        )
        visibility = dict(
            connection.execute(text("SELECT id, visibility FROM chats")).all()
        )
        assert visibility == {guest_chat: 0, own_chat: 1}
    migrate(database, "upgrade", "head")
    counts = migrate_credentials(database, "--apply", data_key=current_key)
    assert counts == {
        "mode": "apply",
        "providers": {"checked": 3, "needs_migration": 0, "migrated": 0},
        "langfuse": {"needs_migration": 0, "migrated": 0},
        "verification": {
            "checked": 1,
            "needs_migration": 0,
            "migrated": 0,
            "snapshots_to_clean": 0,
            "snapshots_cleaned": 0,
        },
    }


@pytest.mark.parametrize("database", ["a5bf19d73012", "7ce3a6161b27"], indirect=True)
def test_provider_storage_join_preserves_each_previously_stamped_lineage(database):
    migrate(database, "upgrade", "head")
    with database.connect() as connection:
        for table in ("llms", "embedding_models", "reranker_models"):
            column_type = connection.execute(
                text(
                    "SELECT DATA_TYPE FROM information_schema.columns WHERE table_schema=DATABASE() AND table_name=:table AND column_name='credentials'"
                ),
                {"table": table},
            ).scalar_one()
            assert column_type.lower() in ("mediumblob", "longblob")


@pytest.mark.parametrize("database", ["9b4c7f109ea2", "b7641c0e8f53"], indirect=True)
def test_scoped_key_join_preserves_grants_and_revocation(database):
    owner = uuid4().hex
    keys = Table("api_keys", MetaData(), autoload_with=database)
    with database.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO users (id, email, hashed_password, is_active, is_superuser, is_verified) "
                "VALUES (:owner, 'client@example.test', 'fixture', 1, 1, 1)"
            ),
            {"owner": owner},
        )
        connection.execute(
            keys.insert(),
            [
                dict(
                    id=key_id,
                    user_id=owner,
                    is_active=active,
                    auth_version=0,
                    hashed_secret="sha256-v2$"
                    + hashlib.sha256(str(key_id).encode()).hexdigest(),
                    api_key_display="fixture",
                    description="Document search",
                    scopes=["retrieve:chunks"],
                    knowledge_base_ids=[42],
                    chat_engine_ids=[],
                    expires_at=datetime(2027, 1, 1),
                )
                for key_id, active in [(1, True), (2, False)]
            ],
        )

    def grants():
        with database.connect() as connection:
            return connection.execute(keys.select().order_by(keys.c.id)).all()

    before = grants()
    migrate(database, "upgrade", "head")
    assert grants() == before
