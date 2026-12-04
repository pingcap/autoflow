"""Require explicit retrieval scopes and finite expiry for new API keys."""

from alembic import op
import sqlalchemy as sa

revision = "65ad0f3c2b81"
down_revision = "4b8e2a70c1d9"
branch_labels = None
depends_on = None


def upgrade():
    present = {c["name"] for c in sa.inspect(op.get_bind()).get_columns("api_keys")}
    for name, typ in (
        ("expires_at", sa.DateTime()),
        ("scopes", sa.JSON()),
        ("knowledge_base_ids", sa.JSON()),
    ):
        if name not in present:
            op.add_column("api_keys", sa.Column(name, typ, nullable=True))
    op.execute(
        "UPDATE api_keys SET is_active = false WHERE is_active AND "
        "(hashed_secret NOT LIKE 'sha256-v2$%' OR expires_at IS NULL OR scopes IS NULL)"
    )


def downgrade():
    # The scoped-key revision on the other lineage shares these columns.
    op.execute("UPDATE api_keys SET is_active = false WHERE is_active")
