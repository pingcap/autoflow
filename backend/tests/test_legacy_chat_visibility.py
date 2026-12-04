from importlib import import_module
from uuid import UUID

from alembic.migration import MigrationContext
from alembic.operations import Operations
from click.testing import CliRunner
import pytest
import sqlalchemy as sa

import repair_chat_visibility as repair


visibility = import_module("app.alembic.versions.8093333c0d87_")


@pytest.mark.parametrize("interrupted", [False, True])
def test_first_visibility_revision_keeps_guest_chats_private(interrupted):
    with sa.create_engine("sqlite://").begin() as connection:
        # The separate TiDB JSON conversion is immaterial for these NULL options.
        connection.connection.driver_connection.create_function(
            "JSON_UNQUOTE", 1, lambda value: value
        )
        connection.exec_driver_sql(
            "CREATE TABLE chats (id INTEGER, user_id INTEGER, engine_options JSON)"
        )
        connection.exec_driver_sql(
            "INSERT INTO chats VALUES (1, NULL, NULL), (2, 7, NULL)"
        )
        if interrupted:
            connection.exec_driver_sql(
                "ALTER TABLE chats ADD visibility SMALLINT NOT NULL DEFAULT 0"
            )
            connection.exec_driver_sql("UPDATE chats SET visibility = 1")
        with Operations.context(MigrationContext.configure(connection)):
            visibility.upgrade()
        assert connection.exec_driver_sql(
            "SELECT visibility FROM chats ORDER BY id"
        ).scalars().all() == [0, int(interrupted)]


def test_reviewed_repair_preserves_other_shares_and_validates_whole_selection(
    monkeypatch,
):
    engine = sa.create_engine("sqlite://")
    monkeypatch.setattr(repair, "engine", engine)
    ids = [UUID(int=i + 1) for i in range(505)]
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE chats (id VARCHAR(32) PRIMARY KEY, user_id INTEGER, visibility INTEGER, title TEXT)"
        )
        connection.exec_driver_sql(
            "INSERT INTO chats VALUES (?, ?, ?, 'preserved')",
            [
                (identifier.hex, 7 if i == 501 else None, 0 if i == 502 else 1)
                for i, identifier in enumerate(ids)
            ],
        )

    # Include an owned chat, a private chat, a missing ID, and a duplicate.
    # Leave the final public guest chat out of the reviewed selection.
    selection = "\n".join(str(i) for i in [*ids[:-1], ids[0], UUID(int=999)])
    runner = CliRunner()

    def run(*args, data=selection):
        return runner.invoke(repair.main, [*args, "-"], input=data)

    assert run("--apply", data=selection + "\ninvalid").exit_code != 0
    assert run().output == "Would make private: 502 of 505 selected chats.\n"
    # A failed later batch can be retried after the earlier batch commits.
    with engine.begin() as connection:
        connection.exec_driver_sql(
            f"CREATE TRIGGER stop_batch BEFORE UPDATE ON chats WHEN OLD.id = '{ids[500].hex}' "
            "BEGIN SELECT RAISE(ABORT, 'fixture'); END"
        )
    failed = run("--apply")
    assert failed.exit_code != 0
    assert ids[500].hex not in failed.output
    assert run().output == "Would make private: 2 of 505 selected chats.\n"
    with engine.begin() as connection:
        connection.exec_driver_sql("DROP TRIGGER stop_batch")
    assert run("--apply").output == "Made private: 2 of 505 selected chats.\n"
    assert run("--apply").output == "Made private: 0 of 505 selected chats.\n"
    with engine.connect() as connection:
        assert set(
            connection.exec_driver_sql(
                "SELECT id FROM chats WHERE visibility = 1"
            ).scalars()
        ) == {ids[501].hex, ids[-1].hex}
        assert connection.exec_driver_sql(
            "SELECT COUNT(*) FROM chats WHERE title = 'preserved'"
        ).scalar_one() == len(ids)
