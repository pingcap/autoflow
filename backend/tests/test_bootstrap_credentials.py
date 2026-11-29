import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from click.testing import CliRunner

import bootstrap
from app.auth import users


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
    result.first.return_value = SimpleNamespace(id=7)
    asyncio.run(bootstrap.reset_admin_password(session, password))
    assert update.await_args.kwargs["new_password"] == password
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
