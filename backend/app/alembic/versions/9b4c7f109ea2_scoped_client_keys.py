"""Store client key grants and retire legacy credentials."""

from alembic import op
import sqlalchemy as sa

revision = "9b4c7f109ea2"
down_revision = "7ce3a6161b27"
branch_labels = None
depends_on = None


def upgrade():
    # TiDB commits DDL independently. A retry may find some columns in place.
    for table, columns in (
        (
            "api_keys",
            (
                ("expires_at", sa.DateTime()),
                ("scopes", sa.JSON()),
                ("knowledge_base_ids", sa.JSON()),
                ("chat_engine_ids", sa.JSON()),
            ),
        ),
        ("chats", (("api_key_id", sa.Integer()),)),
    ):
        existing = {c["name"] for c in sa.inspect(op.get_bind()).get_columns(table)}
        for name, typ in columns:
            if name not in existing:
                op.add_column(table, sa.Column(name, typ, nullable=True))

    op.execute(
        "UPDATE api_keys SET is_active = false WHERE is_active AND "
        "(hashed_secret NOT LIKE 'sha256-v2$%' OR expires_at IS NULL OR scopes IS NULL)"
    )


def downgrade():
    # Older releases ignore grants. Keep additive metadata for a subsequent
    # upgrade and require operators to issue fresh keys after rollback.
    op.execute("UPDATE api_keys SET is_active = false WHERE is_active")
