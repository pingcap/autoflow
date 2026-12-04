"""Add chat visibility with private access for existing conversations.

Revision ID: 8093333c0d87
Revises: 830fd9c44f39
Create Date: 2024-09-24 12:23:48.076576

"""

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = "8093333c0d87"
down_revision = "830fd9c44f39"
branch_labels = None
depends_on = None


def upgrade():
    # TiDB can commit the column before Alembic records the revision.
    existing = None
    if not op.get_context().as_sql:
        existing = next(
            (
                column
                for column in sa.inspect(op.get_bind()).get_columns("chats")
                if column["name"] == "visibility"
            ),
            None,
        )
    if existing is None:
        op.add_column(
            "chats",
            sa.Column(
                "visibility", sa.SmallInteger(), nullable=False, server_default="0"
            ),
        )
    else:
        if not isinstance(existing["type"], sa.SmallInteger) or existing["nullable"]:
            raise RuntimeError("Unexpected definition for chats.visibility")
        # Resume an interrupted upgrade that used the old guest backfill.
        op.execute(
            "UPDATE chats SET visibility = 0 WHERE user_id IS NULL AND visibility = 1"
        )
    op.execute(
        "UPDATE chats SET engine_options = CAST(JSON_UNQUOTE(engine_options) AS JSON);"
    )


def downgrade():
    op.drop_column("chats", "visibility")
