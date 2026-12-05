"""Replace login session bearers with SHA-256 digests."""

import sqlalchemy as sa
from alembic import op

revision = "2dc3a8d74255"
down_revision = "41c3de805729"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    columns = {c["name"] for c in sa.inspect(bind).get_columns("user_sessions")}
    # TiDB commits DDL separately. A retry can arrive after the column rename.
    if "token" in columns:
        with op.batch_alter_table("user_sessions") as batch:
            batch.alter_column(
                "token",
                new_column_name="token_digest",
                existing_type=sa.String(43),
                type_=sa.String(64),
                existing_nullable=False,
            )
    # Legacy bearers fit in 43 characters. A converted digest is always 64.
    # Hash inside TiDB so that original values never enter migration logs.
    update_batch = sa.text(
        "UPDATE user_sessions SET token_digest = LOWER(SHA2(token_digest, 256)) "
        "WHERE CHAR_LENGTH(token_digest) <= 43 LIMIT 1000"
    )
    with op.get_context().autocommit_block():
        updated = bind.execute(update_batch)
        while updated.rowcount == 1000:
            updated = bind.execute(update_batch)
        if bind.execute(
            sa.text(
                "SELECT 1 FROM user_sessions WHERE CHAR_LENGTH(token_digest) <> 64 LIMIT 1"
            )
        ).first():
            raise RuntimeError("Session digest backfill is incomplete")


def downgrade():
    bind = op.get_bind()
    columns = {c["name"] for c in sa.inspect(bind).get_columns("user_sessions")}
    if "token_digest" in columns:
        if bind.execute(sa.text("SELECT 1 FROM user_sessions LIMIT 1")).first():
            raise RuntimeError(
                "End all login sessions before downgrading session storage"
            )
        with op.batch_alter_table("user_sessions") as batch:
            batch.alter_column(
                "token_digest",
                new_column_name="token",
                existing_type=sa.String(64),
                # TiDB supports widening a primary key but rejects shrinking it.
                # The previous application still issues at most 43 characters.
                existing_nullable=False,
            )
