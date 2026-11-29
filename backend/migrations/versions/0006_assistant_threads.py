"""Add durable assistant threads, bounded context metadata, and message rows."""

import json
import uuid

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

revision = "0006_assistant_threads"
down_revision = "0005_web_assistant_metadata"
branch_labels = None
depends_on = None


def _index_names(bind, table_name: str) -> set[str]:
    return {item["name"] for item in inspect(bind).get_indexes(table_name)}


def upgrade() -> None:
    bind = op.get_bind()
    columns = {column["name"]: column for column in inspect(bind).get_columns("assistant_conversations")}
    additions = (
        ("title", sa.String(160), ""),
        ("context_json", sa.Text(), "{}"),
        ("turn_count", sa.Integer(), "1"),
    )
    for name, column_type, default in additions:
        if name not in columns:
            op.add_column(
                "assistant_conversations",
                sa.Column(name, column_type, nullable=False, server_default=default),
            )

    if "updated_at" not in columns:
        # SQLite cannot add a NOT NULL column without a constant default to a
        # populated table. Add it nullable, backfill, then enforce the model.
        op.add_column("assistant_conversations", sa.Column("updated_at", sa.DateTime(), nullable=True))

    op.execute(
        sa.text("UPDATE assistant_conversations SET title = substr(question, 1, 160) WHERE title IS NULL OR title = ''")
    )
    op.execute(
        sa.text(
            "UPDATE assistant_conversations SET context_json = '{}' WHERE context_json IS NULL OR context_json = ''"
        )
    )
    op.execute(sa.text("UPDATE assistant_conversations SET turn_count = 1 WHERE turn_count IS NULL OR turn_count < 1"))
    op.execute(sa.text("UPDATE assistant_conversations SET updated_at = created_at WHERE updated_at IS NULL"))

    updated_column = next(
        column for column in inspect(bind).get_columns("assistant_conversations") if column["name"] == "updated_at"
    )
    if updated_column["nullable"]:
        if bind.dialect.name == "sqlite":
            with op.batch_alter_table("assistant_conversations", recreate="always") as batch_op:
                batch_op.alter_column("updated_at", existing_type=sa.DateTime(), nullable=False)
        else:
            op.alter_column(
                "assistant_conversations",
                "updated_at",
                existing_type=sa.DateTime(),
                nullable=False,
            )

    if "ix_assistant_conversations_updated_at" not in _index_names(bind, "assistant_conversations"):
        op.create_index("ix_assistant_conversations_updated_at", "assistant_conversations", ["updated_at"])

    tables = set(inspect(bind).get_table_names())
    if "assistant_messages" not in tables:
        op.create_table(
            "assistant_messages",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column(
                "conversation_id",
                sa.String(36),
                sa.ForeignKey("assistant_conversations.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            sa.Column("turn_index", sa.Integer(), nullable=False),
            sa.Column("role", sa.String(16), nullable=False),
            sa.Column("content", sa.Text(), nullable=False),
            sa.Column("response_json", sa.Text(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.UniqueConstraint("conversation_id", "turn_index", "role", name="uq_assistant_message_turn_role"),
        )

    message_indexes = (
        ("ix_assistant_messages_conversation_id", ["conversation_id"], False),
        ("ix_assistant_messages_user_id", ["user_id"], False),
        ("ix_assistant_messages_conversation_turn", ["conversation_id", "turn_index"], False),
        ("ix_assistant_messages_user_created", ["user_id", "created_at"], False),
        ("ix_assistant_messages_created_at", ["created_at"], False),
    )
    existing_message_indexes = _index_names(bind, "assistant_messages")
    for name, column_names, unique in message_indexes:
        if name not in existing_message_indexes:
            op.create_index(name, "assistant_messages", column_names, unique=unique)

    _backfill_legacy_messages(bind)


def _decode_json(value: str | None, default: list | dict) -> list | dict:
    try:
        decoded = json.loads(value or "")
    except (TypeError, ValueError):
        return default
    return decoded if isinstance(decoded, type(default)) else default


def _backfill_legacy_messages(bind) -> None:
    conversations = sa.Table("assistant_conversations", sa.MetaData(), autoload_with=bind)
    messages = sa.Table("assistant_messages", sa.MetaData(), autoload_with=bind)
    for record in bind.execute(sa.select(conversations)).mappings():
        existing_roles = set(
            bind.execute(
                sa.select(messages.c.role).where(messages.c.conversation_id == record["id"], messages.c.turn_index == 1)
            ).scalars()
        )
        response = {
            "answer": record["answer"],
            "explanation": record["explanation"],
            "common_causes": _decode_json(record["common_causes_json"], []),
            "self_care": _decode_json(record["self_care_json"], []),
            "warning_signs": _decode_json(record["warning_signs_json"], []),
            "follow_up_questions": _decode_json(record["follow_up_questions_json"], []),
            "limitations": record["limitations"],
            "professional_care": record["professional_care"],
            "caution": record["caution"],
            "sources": _decode_json(record["sources_json"], []),
            "retrieval_status": record["retrieval_status"],
            "generation": record["generation"],
            "retrieval_mode": record["retrieval_mode"],
            "live_search_status": record["live_search_status"],
            "conversation_id": record["id"],
        }
        rows = []
        if "user" not in existing_roles:
            rows.append(
                {
                    "id": str(uuid.uuid4()),
                    "conversation_id": record["id"],
                    "user_id": record["user_id"],
                    "turn_index": 1,
                    "role": "user",
                    "content": record["question"],
                    "response_json": None,
                    "created_at": record["created_at"],
                }
            )
        if "assistant" not in existing_roles:
            rows.append(
                {
                    "id": str(uuid.uuid4()),
                    "conversation_id": record["id"],
                    "user_id": record["user_id"],
                    "turn_index": 1,
                    "role": "assistant",
                    "content": record["answer"],
                    "response_json": json.dumps(response, ensure_ascii=False),
                    "created_at": record["created_at"],
                }
            )
        if rows:
            bind.execute(sa.insert(messages), rows)


def downgrade() -> None:
    tables = set(inspect(op.get_bind()).get_table_names())
    if "assistant_messages" in tables:
        op.drop_table("assistant_messages")
    columns = {column["name"] for column in inspect(op.get_bind()).get_columns("assistant_conversations")}
    indexes = _index_names(op.get_bind(), "assistant_conversations")
    if "ix_assistant_conversations_updated_at" in indexes:
        op.drop_index("ix_assistant_conversations_updated_at", table_name="assistant_conversations")
    for name in ("updated_at", "turn_count", "context_json", "title"):
        if name in columns:
            op.drop_column("assistant_conversations", name)
