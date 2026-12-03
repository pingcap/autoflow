"""Track the delivery that owns an evaluation item."""

import sqlalchemy as sa
from alembic import op

revision = "81c0674ecf1a"
down_revision = "d9b8ae6762c1"
branch_labels = None
depends_on = None


def has_worker_claim() -> bool:
    # TiDB may commit the DDL before Alembic records the new revision.
    for column in sa.inspect(op.get_bind()).get_columns("evaluation_task_items"):
        if column["name"] == "worker_task_id":
            column_type = column["type"]
            if not (
                isinstance(column_type, sa.VARCHAR)
                and column_type.length == 255
                and column["nullable"]
            ):
                raise RuntimeError(
                    "Unexpected definition for evaluation_task_items.worker_task_id"
                )
            return True
    return False


def upgrade():
    if not op.get_context().as_sql and has_worker_claim():
        return
    op.add_column(
        "evaluation_task_items",
        sa.Column("worker_task_id", sa.String(255), nullable=True),
    )


def downgrade():
    if op.get_context().as_sql:
        raise RuntimeError("Downgrade online to check for active evaluation claims")
    if not has_worker_claim():
        return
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
