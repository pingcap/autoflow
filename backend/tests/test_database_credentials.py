from urllib.parse import quote

import pytest
from pydantic import ValidationError
from sqlalchemy.engine import make_url

from app.core.config import Settings


@pytest.mark.parametrize("environment", ["staging", "production"])
@pytest.mark.parametrize(
    "username,password",
    [
        ("root", "fixture-password"),
        ("12345.ROOT", "fixture-password"),
        (" ", "fixture-password"),
        ("app", ""),
        ("app", "  "),
    ],
)
def test_deployments_require_a_named_account_and_password(
    environment, username, password
):
    with pytest.raises(ValidationError, match="application database account") as exc:
        Settings(
            _env_file=None,
            ENVIRONMENT=environment,
            TIDB_USER=username,
            TIDB_PASSWORD=password,
        )
    assert "fixture-password" not in str(exc.value)


def test_default_environment_requires_credentials_while_local_is_explicit(monkeypatch):
    for key in ("ENVIRONMENT", "TIDB_USER", "TIDB_PASSWORD"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValidationError, match="TIDB_USER"):
        Settings(_env_file=None)
    with pytest.raises(ValidationError, match="TIDB_PASSWORD"):
        Settings(_env_file=None, TIDB_USER="application")
    local = Settings(_env_file=None, ENVIRONMENT="local")
    assert (local.TIDB_USER, local.TIDB_PASSWORD.get_secret_value()) == ("root", "")


def test_both_drivers_receive_the_original_credentials_without_serializing_them():
    name = "1234.autoflow"
    password = "example@/#?%+: ü"
    config = Settings(
        _env_file=None,
        ENVIRONMENT="production",
        TIDB_HOST="127.0.0.1",
        TIDB_DATABASE="app",
        TIDB_USER=name,
        TIDB_PASSWORD=password,
    )
    for value, driver in [
        (config.SQLALCHEMY_DATABASE_URI, "mysql+pymysql"),
        (config.SQLALCHEMY_ASYNC_DATABASE_URI, "mysql+asyncmy"),
    ]:
        url = make_url(str(value))
        assert url.drivername == driver
        assert (url.username, url.password, url.database) == (name, password, "app")
    for display in (repr(config), str(config.model_dump()), config.model_dump_json()):
        assert password not in display
        assert quote(password, safe="") not in display
        assert "mysql+" not in display
