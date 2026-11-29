"""Persist web retrieval status and structured evidence sections."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

revision = "0005_web_assistant_metadata"
down_revision = "0004_rag_assistant"
branch_labels = None
depends_on = None


def upgrade() -> None:
    columns = {column["name"] for column in inspect(op.get_bind()).get_columns("assistant_conversations")}
    additions = (
        ("common_causes_json", sa.Text(), "[]"),
        ("self_care_json", sa.Text(), "[]"),
        ("warning_signs_json", sa.Text(), "[]"),
        ("follow_up_questions_json", sa.Text(), "[]"),
        ("retrieval_mode", sa.String(40), "local_only"),
        ("live_search_status", sa.String(40), "disabled"),
    )
    for name, column_type, default in additions:
        if name not in columns:
            op.add_column(
                "assistant_conversations",
                sa.Column(name, column_type, nullable=False, server_default=default),
            )


def downgrade() -> None:
    columns = {column["name"] for column in inspect(op.get_bind()).get_columns("assistant_conversations")}
    for name in (
        "live_search_status",
        "retrieval_mode",
        "warning_signs_json",
        "follow_up_questions_json",
        "self_care_json",
        "common_causes_json",
    ):
        if name in columns:
            op.drop_column("assistant_conversations", name)
