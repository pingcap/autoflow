"""Track the delivery that owns an evaluation item."""

import sqlalchemy as sa
from alembic import op

revision = "81c0674ecf1a"
down_revision = "d9b8ae6762c1"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "evaluation_task_items",
        sa.Column("worker_task_id", sa.String(255), nullable=True),
    )


def downgrade():
    if (
        op.get_bind()
        .execute(
            sa.text(
                "SELECT 1 FROM evaluation_task_items WHERE worker_task_id IS NOT NULL LIMIT 1"
            )
        )
        .first()
    ):
        raise RuntimeError("Drain claimed evaluation items before downgrading")
    op.drop_column("evaluation_task_items", "worker_task_id")
