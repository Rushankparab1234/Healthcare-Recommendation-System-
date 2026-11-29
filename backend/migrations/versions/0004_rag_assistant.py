import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

revision = "0004_rag_assistant"
down_revision = "0003_backend_platform_expansion"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    tables = set(inspect(bind).get_table_names())
    if "assistant_conversations" not in tables:
        op.create_table(
            "assistant_conversations",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            sa.Column("question", sa.Text(), nullable=False),
            sa.Column("answer", sa.Text(), nullable=False),
            sa.Column("explanation", sa.Text(), nullable=False, server_default=""),
            sa.Column("limitations", sa.Text(), nullable=False, server_default=""),
            sa.Column("professional_care", sa.Text(), nullable=False, server_default=""),
            sa.Column("caution", sa.String(500), nullable=False, server_default=""),
            sa.Column("sources_json", sa.Text(), nullable=False, server_default="[]"),
            sa.Column("retrieval_status", sa.String(40), nullable=False),
            sa.Column("generation", sa.String(80), nullable=False),
            sa.Column("created_at", sa.DateTime(), nullable=False),
        )
        op.create_index("ix_assistant_conversations_user_id", "assistant_conversations", ["user_id"])
        op.create_index("ix_assistant_conversations_user_created", "assistant_conversations", ["user_id", "created_at"])
        op.create_index("ix_assistant_conversations_retrieval_status", "assistant_conversations", ["retrieval_status"])
        op.create_index("ix_assistant_conversations_created_at", "assistant_conversations", ["created_at"])
    if "assistant_feedback" not in tables:
        op.create_table(
            "assistant_feedback",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column(
                "conversation_id",
                sa.String(36),
                sa.ForeignKey("assistant_conversations.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            sa.Column("helpful", sa.Boolean(), nullable=False),
            sa.Column("comment", sa.String(500), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False),
        )
        op.create_index("ix_assistant_feedback_conversation_id", "assistant_feedback", ["conversation_id"])
        op.create_index("ix_assistant_feedback_user_id", "assistant_feedback", ["user_id"])


def downgrade() -> None:
    op.drop_table("assistant_feedback")
    op.drop_table("assistant_conversations")
