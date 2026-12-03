from importlib import import_module

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations


migration = import_module("app.alembic.versions.4b8e2a70c1d9_credential_versions")


def check_migration(connection):
    connection.exec_driver_sql("CREATE TABLE users (id INTEGER PRIMARY KEY)")
    connection.exec_driver_sql(
        "CREATE TABLE user_sessions (token VARCHAR(32) PRIMARY KEY, user_id INTEGER NOT NULL)"
    )
    connection.exec_driver_sql(
        "CREATE TABLE api_keys (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, is_active BOOLEAN NOT NULL)"
    )
    connection.exec_driver_sql("INSERT INTO users VALUES (1), (2)")
    connection.exec_driver_sql("INSERT INTO user_sessions VALUES ('original', 2)")
    connection.exec_driver_sql("INSERT INTO api_keys VALUES (1, 2, true)")
    # TiDB can commit one ALTER before Alembic records the completed revision.
    connection.exec_driver_sql(
        "ALTER TABLE users ADD COLUMN auth_version INTEGER NOT NULL DEFAULT 0"
    )
    with Operations.context(MigrationContext.configure(connection)):
        migration.upgrade()
        migration.upgrade()
        assert (
            connection.exec_driver_sql(
                "SELECT auth_version FROM user_sessions"
            ).scalar_one()
            == 0
        )
        connection.exec_driver_sql("UPDATE users SET auth_version = 1 WHERE id = 1")
        connection.exec_driver_sql(
            "INSERT INTO user_sessions VALUES ('obsolete', 1, 0), ('current', 1, 1)"
        )
        connection.exec_driver_sql(
            "INSERT INTO api_keys VALUES (2, 1, true, 0), (3, 1, true, 1), (4, 2, false, 0)"
        )
        migration.downgrade()
        migration.downgrade()
    assert set(
        connection.exec_driver_sql("SELECT token FROM user_sessions").scalars()
    ) == {"original", "current"}
    assert set(
        connection.exec_driver_sql("SELECT id FROM api_keys WHERE is_active").scalars()
    ) == {1, 3}


def test_version_migration_is_restartable_and_downgrade_preserves_current_credentials():
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        check_migration(connection)
    engine.dispose()


def test_incompatible_partial_version_column_stops_migration():
    engine = sa.create_engine("sqlite://")
    with (
        engine.begin() as connection,
        Operations.context(MigrationContext.configure(connection)),
    ):
        connection.exec_driver_sql("CREATE TABLE users (auth_version INTEGER)")
        with pytest.raises(RuntimeError, match="Unexpected definition"):
            migration.upgrade()
    engine.dispose()
