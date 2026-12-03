"""Version login sessions and API keys with their issuing account."""

from alembic import op
import sqlalchemy as sa

revision = "4b8e2a70c1d9"
down_revision = "04947f9684ab"
branch_labels = None
depends_on = None

TABLES = ("users", "user_sessions", "api_keys")


def has_version(table):
    for column in sa.inspect(op.get_bind()).get_columns(table):
        if column["name"] == "auth_version":
            default = str(column["default"]).strip("()'\"")
            if (
                column["type"].__visit_name__.upper() != "INTEGER"
                or column["nullable"]
                or default != "0"
            ):
                raise RuntimeError(f"Unexpected definition for {table}.auth_version")
            return True
    return False


def upgrade():
    for table in TABLES:
        if op.get_context().as_sql or not has_version(table):
            op.add_column(
                table,
                sa.Column(
                    "auth_version", sa.Integer(), nullable=False, server_default="0"
                ),
            )


def downgrade():
    # A downgrade removes the version check. Retire obsolete credentials first,
    # including those issued by a login that finished after a password reset.
    offline = op.get_context().as_sql
    for table in ("user_sessions", "api_keys"):
        if not offline and not has_version(table):
            continue
        current = f"SELECT 1 FROM users WHERE users.id = {table}.user_id AND users.auth_version = {table}.auth_version"
        if table == "user_sessions":
            op.execute(f"DELETE FROM user_sessions WHERE NOT EXISTS ({current})")
        else:
            op.execute(
                f"UPDATE api_keys SET is_active = false WHERE is_active AND NOT EXISTS ({current})"
            )
        op.drop_column(table, "auth_version")
    if offline or has_version("users"):
        op.drop_column("users", "auth_version")
