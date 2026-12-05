import pytest
from pydantic import ValidationError

from app.core.config import Settings


@pytest.mark.parametrize("environment", ["staging", "production"])
@pytest.mark.parametrize(
    "user,password",
    [
        ("root", "fixture-password"),
        ("12345.ROOT", "fixture-password"),
        (" ", "fixture-password"),
        ("app", ""),
        ("app", "  "),
    ],
)
def test_deployments_require_a_named_database_account_and_password(
    environment, user, password
):
    with pytest.raises(ValidationError) as exc:
        Settings(
            _env_file=None,
            ENVIRONMENT=environment,
            TIDB_USER=user,
            TIDB_PASSWORD=password,
        )
    assert "application database account" in str(exc.value)
    assert "fixture-password" not in str(exc.value)


def test_deployment_credentials_and_explicit_disposable_database():
    deployed = Settings(
        _env_file=None,
        ENVIRONMENT="production",
        TIDB_USER="12345.autoflow",
        TIDB_PASSWORD="fixture-password",
    )
    assert deployed.TIDB_USER == "12345.autoflow"
    local = Settings(
        _env_file=None, ENVIRONMENT="local", TIDB_USER="root", TIDB_PASSWORD=""
    )
    assert local.TIDB_USER == "root"
