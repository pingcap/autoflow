"""Index the existing display hint used before API key verification."""

from alembic import op

revision = "14daa70dce43"
down_revision = "04947f9684ab"
branch_labels = None
depends_on = None


def upgrade():
    op.create_index("ix_api_keys_api_key_display", "api_keys", ["api_key_display"])


def downgrade():
    op.drop_index("ix_api_keys_api_key_display", table_name="api_keys")
