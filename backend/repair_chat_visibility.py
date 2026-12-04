"""Withdraw selected historical guest shares during offline maintenance."""

from uuid import UUID

import click
from sqlalchemy import bindparam, text
from sqlalchemy.exc import SQLAlchemyError

from app.core.db import engine


@click.command()
@click.argument("id_file", type=click.File("r", encoding="utf-8"))
@click.option("--apply", is_flag=True, help="Make the matching guest chats private.")
def main(id_file, apply):
    """Read one reviewed chat UUID per line from ID_FILE."""
    # Validate the entire selection before committing any batch.
    selected = set()
    for line_number, line in enumerate(id_file, start=1):
        if line.strip():
            try:
                selected.add(UUID(line.strip()).hex)
            except ValueError:
                raise click.ClickException(
                    f"Invalid chat UUID on line {line_number}"
                ) from None

    predicate = "WHERE user_id IS NULL AND visibility = 1 AND id IN :ids"
    sql = "UPDATE chats SET visibility = 0 " if apply else "SELECT COUNT(*) FROM chats "
    statement = text(sql + predicate).bindparams(bindparam("ids", expanding=True))
    ids = sorted(selected)
    count = 0
    for start in range(0, len(ids), 500):
        try:
            with engine.begin() as connection:
                result = connection.execute(
                    statement, {"ids": ids[start : start + 500]}
                )
                count += result.rowcount if apply else result.scalar_one()
        except SQLAlchemyError:
            raise click.ClickException(
                "Database operation failed. Rerun with the same selection after resolving the error."
            ) from None
    action = "Made private" if apply else "Would make private"
    click.echo(f"{action}: {count} of {len(ids)} selected chats.")


if __name__ == "__main__":
    main()
