"""Track source retirement and unfinished physical upload erasure."""

from alembic import op
import sqlalchemy as sa

revision = "073d2a7689cb"
down_revision = "ef94a4e080f3"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "upload_erasures",
        sa.Column("upload_id", sa.Integer(), primary_key=True, autoincrement=False),
        sa.Column("owner_id", sa.Uuid(), nullable=False),
        sa.Column("path", sa.String(255), nullable=True),
    )


def downgrade():
    if (
        op.get_bind()
        .execute(
            sa.text("SELECT 1 FROM upload_erasures WHERE path IS NOT NULL LIMIT 1")
        )
        .first()
    ):
        raise RuntimeError("Finish committed file unlinks before downgrading")
    op.drop_table("upload_erasures")
