import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml
from click.testing import CliRunner
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

import bootstrap
from app.auth import users
from app.models import ApiKey, User, UserSession


def test_e2e_services_take_their_signing_key_from_the_test_run():
    compose = Path(__file__).resolve().parents[2] / "e2e" / "docker-compose.yml"
    services = yaml.safe_load(compose.read_text())["services"]
    for name in ("backend", "background"):
        assert (
            services[name]["environment"]["SECRET_KEY"] == "${E2E_BACKEND_SECRET_KEY:-}"
        )


def test_create_and_reset_keep_password_out_of_output(monkeypatch, capsys):
    password = "test-password-for-bootstrap"
    session = AsyncMock()
    result = MagicMock()
    session.exec.return_value = result
    create = AsyncMock()
    update = AsyncMock()
    monkeypatch.setattr(users, "create_user", create)
    monkeypatch.setattr(users, "update_user_password", update)

    result.first.return_value = None
    assert asyncio.run(bootstrap.ensure_admin_user(session, password=password))
    assert create.await_args.kwargs["password"] == password
    result.all.return_value = [7]
    asyncio.run(bootstrap.reset_admin_password(session, password))
    update.assert_awaited_once_with(session, user_id=7, new_password=password)
    captured = capsys.readouterr()
    assert password not in captured.out + captured.err


def test_password_from_standard_input(monkeypatch):
    run = AsyncMock()
    monkeypatch.setattr(bootstrap, "bootstrap", run)
    password = "test-password-from-standard-input"
    result = CliRunner().invoke(
        bootstrap.main, ["--password-stdin"], input=password + "\n"
    )
    assert result.exit_code == 0, result.output
    run.assert_awaited_once_with(None, password, False)
    assert password not in result.output


@pytest.fixture
def reset_database(tmp_path):
    return create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'users.db'}", poolclass=NullPool
    )


def test_cli_reset_requires_one_existing_administrator(reset_database, monkeypatch):
    engine = reset_database

    @asynccontextmanager
    async def session():
        async with AsyncSession(engine, expire_on_commit=False) as db:
            yield db

    async def seed():
        async with engine.begin() as conn:
            for model in (User, UserSession, ApiKey):
                await conn.run_sync(model.__table__.create)
        async with session() as db:
            db.add(
                User(
                    email="member@example.org",
                    hashed_password="member",
                    is_superuser=False,
                )
            )
            await db.commit()

    async def add_admin(name):
        async with session() as db:
            db.add(
                User(
                    email=f"{name}@example.org", hashed_password=name, is_superuser=True
                )
            )
            await db.commit()

    async def passwords():
        async with session() as db:
            return dict((await db.exec(select(User.email, User.hashed_password))).all())

    monkeypatch.setattr(bootstrap, "get_db_async_session_context", session)
    init_engine = AsyncMock()
    monkeypatch.setattr(bootstrap, "ensure_default_chat_engine", init_engine)
    password = "fixture-only-new-passphrase"

    def reset(*args):
        result = CliRunner().invoke(
            bootstrap.main, ["-r", "--password-stdin", *args], input=password + "\n"
        )
        assert password not in result.output
        return result

    try:
        asyncio.run(seed())
        assert reset("--email", "missing@example.org").exit_code == 1
        assert asyncio.run(passwords()) == {"member@example.org": "member"}
        asyncio.run(add_admin("first"))
        assert reset().exit_code == 0
        first_hash = asyncio.run(passwords())["first@example.org"]
        assert users.UserManager(None).password_helper.verify_and_update(
            password, first_hash
        )[0]
        asyncio.run(add_admin("second"))
        before = asyncio.run(passwords())
        for args in (
            (),
            ("--email", "missing@example.org"),
            ("--email", "member@example.org"),
        ):
            result = reset(*args)
            assert result.exit_code == 1
            assert "administrator" in result.output.lower()
            assert asyncio.run(passwords()) == before
        assert reset("--email", "SECOND@example.org").exit_code == 0
        after = asyncio.run(passwords())
        assert after["first@example.org"] == before["first@example.org"]
        assert after["member@example.org"] == before["member@example.org"]
        assert users.UserManager(None).password_helper.verify_and_update(
            password, after["second@example.org"]
        )[0]
        assert init_engine.await_count == 2
    finally:
        asyncio.run(engine.dispose())


def test_account_notification_logs_omit_tokens(caplog, capsys):
    manager = users.UserManager(None)
    user = SimpleNamespace(id=7)
    token = "test-notification-value"
    with caplog.at_level(logging.INFO, logger=users.__name__):
        asyncio.run(manager.on_after_forgot_password(user, token))
        asyncio.run(manager.on_after_request_verify(user, token))
    assert len(caplog.records) == 2
    captured = capsys.readouterr()
    assert token not in caplog.text + captured.out + captured.err


def test_duplicate_account_log_omits_email(monkeypatch, caplog):
    manager = AsyncMock()
    manager.create.side_effect = users.UserAlreadyExists()
    monkeypatch.setattr(users, "get_user_db_context", MagicMock())
    manager_context = MagicMock()
    manager_context.return_value.__aenter__.return_value = manager
    monkeypatch.setattr(users, "get_user_manager_context", manager_context)
    email = "private-registration@example.org"
    with pytest.raises(users.UserAlreadyExists):
        asyncio.run(users.create_user(AsyncMock(), email, "fixture-password"))
    assert "duplicate account" in caplog.text
    assert email not in caplog.text
