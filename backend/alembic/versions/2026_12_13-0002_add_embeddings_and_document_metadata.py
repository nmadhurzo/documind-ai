"""add embeddings and document metadata

Phase 5: chunks get a 1024-dimension embedding vector (BAAI/bge-m3) with an
HNSW index for fast cosine-distance search; documents get ingestion metadata.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-13
"""
from typing import Sequence, Union

import pgvector.sqlalchemy
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0002"
down_revision: Union[str, Sequence[str], None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("chunks", sa.Column("embedding", pgvector.sqlalchemy.Vector(dim=1024), nullable=True))
    # HNSW graph index for approximate nearest-neighbour search with the <=> (cosine) operator.
    # m = links per node, ef_construction = build-time search width (pgvector defaults).
    op.create_index(
        "ix_chunks_embedding_hnsw",
        "chunks",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.add_column("documents", sa.Column("storage_path", sa.String(length=500), nullable=True))
    op.add_column("documents", sa.Column("page_numbering", sa.String(length=20), nullable=True))
    op.add_column(
        "documents",
        sa.Column(
            "warnings",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default="[]",
            nullable=False,
        ),
    )


def downgrade() -> None:
    op.drop_column("documents", "warnings")
    op.drop_column("documents", "page_numbering")
    op.drop_column("documents", "storage_path")
    op.drop_index("ix_chunks_embedding_hnsw", table_name="chunks", postgresql_using="hnsw")
    op.drop_column("chunks", "embedding")
