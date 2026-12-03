from importlib import import_module
from io import StringIO

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations


migration = import_module("app.alembic.versions.81c0674ecf1a_evaluation_worker_claim")


def test_offline_upgrade_sql_and_online_downgrade_requirement():
    output = StringIO()
    context = MigrationContext.configure(
        dialect_name="mysql", opts={"as_sql": True, "output_buffer": output}
    )
    with Operations.context(context):
        migration.upgrade()
        assert "ADD COLUMN worker_task_id VARCHAR(255)" in output.getvalue()
        with pytest.raises(RuntimeError, match="Downgrade online"):
            migration.downgrade()
    assert "DROP" not in output.getvalue()


def test_restart_after_committed_ddl_preserves_the_row_and_its_claim():
    with sa.create_engine("sqlite://").begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE evaluation_task_items (id INTEGER PRIMARY KEY)"
        )
        connection.exec_driver_sql("INSERT INTO evaluation_task_items VALUES (1)")
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
            connection.exec_driver_sql(
                "UPDATE evaluation_task_items SET worker_task_id='fixture-run'"
            )
            migration.upgrade()
            assert (
                connection.exec_driver_sql(
                    "SELECT worker_task_id FROM evaluation_task_items"
                ).scalar_one()
                == "fixture-run"
            )
            with pytest.raises(RuntimeError, match="Drain claimed"):
                migration.downgrade()
            connection.exec_driver_sql(
                "UPDATE evaluation_task_items SET worker_task_id=NULL"
            )
            migration.downgrade()
            migration.downgrade()
        assert connection.exec_driver_sql(
            "SELECT * FROM evaluation_task_items"
        ).one() == (1,)


@pytest.mark.parametrize("direction", [migration.upgrade, migration.downgrade])
def test_incompatible_existing_column_requires_review(direction):
    with sa.create_engine("sqlite://").begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE evaluation_task_items (id INTEGER, worker_task_id INTEGER)"
        )
        with Operations.context(MigrationContext.configure(connection)):
            with pytest.raises(RuntimeError, match="Unexpected definition"):
                direction()
        assert len(sa.inspect(connection).get_columns("evaluation_task_items")) == 2
