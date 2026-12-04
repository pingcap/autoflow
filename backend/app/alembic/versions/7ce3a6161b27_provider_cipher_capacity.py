"""Allow authenticated provider credentials to retain the full legacy capacity."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.mysql import MEDIUMBLOB

revision = "7ce3a6161b27"
down_revision = "3750ac81e4d9"
branch_labels = None
depends_on = None

TABLES = ("llms", "embedding_models", "reranker_models")


def upgrade():
    bind = op.get_bind()
    if bind.dialect.name in ("mysql", "mariadb"):
        for table in TABLES:
            columns = sa.inspect(bind).get_columns(table)
            current = next(
                col["type"] for col in columns if col["name"] == "credentials"
            )
            if type(current).__name__.upper() in ("BLOB", "TINYBLOB"):
                op.alter_column(
                    table,
                    "credentials",
                    existing_type=current,
                    type_=MEDIUMBLOB(),
                    existing_nullable=True,
                )


def downgrade():
    # Earlier binaries can read a wider binary column. Shrinking it could lose
    # a valid authenticated envelope. The offline rollback restores old blobs.
    pass
