from importlib import import_module

from alembic.migration import MigrationContext
from alembic.operations import Operations
import sqlalchemy as sa


def test_scoped_key_upgrade_can_resume_and_rollback():
    revision = import_module("app.alembic.versions.9b4c7f109ea2_scoped_client_keys")
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE api_keys (id INTEGER PRIMARY KEY, hashed_secret TEXT, "
            "is_active BOOLEAN, expires_at DATETIME)"
        )
        connection.exec_driver_sql("CREATE TABLE chats (id INTEGER PRIMARY KEY)")
        connection.exec_driver_sql("INSERT INTO api_keys VALUES (1, 'legacy', 1, NULL)")
        with Operations.context(MigrationContext.configure(connection)):
            revision.upgrade()
            connection.exec_driver_sql(
                "INSERT INTO api_keys (id, hashed_secret, is_active, expires_at, scopes) "
                """VALUES (2, 'sha256-v2$fixture', 1, '2027-01-01', '["chat:write"]')"""
            )
            revision.upgrade()
            assert connection.exec_driver_sql(
                "SELECT is_active FROM api_keys ORDER BY id"
            ).scalars().all() == [False, True]
            revision.downgrade()
            revision.upgrade()
            assert (
                connection.exec_driver_sql(
                    "SELECT count(*) FROM api_keys WHERE is_active"
                ).scalar_one()
                == 0
            )
        assert "api_key_id" in {
            c["name"] for c in sa.inspect(connection).get_columns("chats")
        }
    engine.dispose()
