"""Bind chat-capable API keys to engines and their own conversations."""

from alembic import op
import sqlalchemy as sa

revision = "0d7c24a5b6f8"
down_revision = "8f4c62e10a93"
branch_labels = None
depends_on = None


def upgrade():
    for table, name, typ in (
        ("api_keys", "chat_engine_ids", sa.JSON()),
        ("chats", "api_key_id", sa.Integer()),
    ):
        if name not in {
            c["name"] for c in sa.inspect(op.get_bind()).get_columns(table)
        }:
            op.add_column(table, sa.Column(name, typ, nullable=True))


def downgrade():
    # Retain metadata shared with the scoped-key revision on the other lineage.
    op.execute("UPDATE api_keys SET is_active = false WHERE is_active")
