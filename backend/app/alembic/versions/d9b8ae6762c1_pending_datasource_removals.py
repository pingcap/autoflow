"""Record the retired knowledge-base membership until its resources are purged."""

import sqlalchemy as sa
from alembic import op

revision = "d9b8ae6762c1"
down_revision = "14daa70dce43"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "pending_datasource_removals",
        sa.Column(
            "knowledge_base_id",
            sa.Integer,
            sa.ForeignKey("knowledge_bases.id"),
            primary_key=True,
        ),
        sa.Column(
            "data_source_id",
            sa.Integer,
            sa.ForeignKey("data_sources.id"),
            primary_key=True,
        ),
    )


def downgrade():
    connection = op.get_bind()
    if connection.execute(
        sa.text("SELECT 1 FROM pending_datasource_removals LIMIT 1")
    ).first():
        raise RuntimeError("Drain pending data source removals before downgrading")
    op.drop_table("pending_datasource_removals")
