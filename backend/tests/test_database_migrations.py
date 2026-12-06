import os
import subprocess
import sys
from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory
from app.database.session import Base
from app.models import ProviderInteraction, RevokedToken, User, UserPreference
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateTable

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def test_alembic_migrations_have_one_linear_head():
    config = Config(str(REPOSITORY_ROOT / "alembic.ini"))
    scripts = ScriptDirectory.from_config(config)
    revisions = list(scripts.walk_revisions())

    assert len(scripts.get_heads()) == 1
    assert sum(revision.down_revision is None for revision in revisions) == 1
    assert all(revision.down_revision is None or isinstance(revision.down_revision, str) for revision in revisions)


def test_alembic_upgrade_head_on_fresh_sqlite_database(tmp_path):
    db_file = tmp_path / "fresh_alembic.db"
    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{db_file.as_posix()}"
    env["APP_ENV"] = "development"

    alembic_exe = Path(sys.executable).parent / ("alembic.exe" if os.name == "nt" else "alembic")
    cmd = (
        [str(alembic_exe), "upgrade", "head"]
        if alembic_exe.exists()
        else [sys.executable, "-m", "alembic", "upgrade", "head"]
    )
    result = subprocess.run(cmd, cwd=REPOSITORY_ROOT, env=env, capture_output=True, text=True, check=True)
    assert result.returncode == 0

    fresh_engine = create_engine(env["DATABASE_URL"])
    tables = set(inspect(fresh_engine).get_table_names())
    expected = {
        "users",
        "patient_profiles",
        "user_preferences",
        "providers",
        "saved_providers",
        "provider_interactions",
        "symptom_assessments",
        "recommendations",
        "feedback",
        "assistant_conversations",
        "assistant_feedback",
        "assistant_messages",
        "revoked_tokens",
        "alembic_version",
    }
    assert expected.issubset(tables)
    conversation_columns = {col["name"] for col in inspect(fresh_engine).get_columns("assistant_conversations")}
    assert {
        "question",
        "sources_json",
        "retrieval_status",
        "caution",
        "common_causes_json",
        "self_care_json",
        "warning_signs_json",
        "retrieval_mode",
        "live_search_status",
        "follow_up_questions_json",
        "title",
        "context_json",
        "turn_count",
        "updated_at",
    }.issubset(conversation_columns)
    fresh_engine.dispose()


def test_0006_recovers_partial_message_table_and_backfills_missing_roles(tmp_path):
    db_file = tmp_path / "partial_assistant_threads.db"
    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{db_file.as_posix()}"
    env["APP_ENV"] = "development"
    alembic_exe = Path(sys.executable).parent / ("alembic.exe" if os.name == "nt" else "alembic")
    cmd = (
        [str(alembic_exe), "upgrade", "0005_web_assistant_metadata"]
        if alembic_exe.exists()
        else [sys.executable, "-m", "alembic", "upgrade", "0005_web_assistant_metadata"]
    )
    subprocess.run(cmd, cwd=REPOSITORY_ROOT, env=env, capture_output=True, text=True, check=True)

    partial_engine = create_engine(env["DATABASE_URL"])
    conversation_id = "a0fc91e9-7ca8-4124-af93-12d756cdb4b9"
    with Session(partial_engine) as session:
        user = User(email="migration@example.test", full_name="Migration Test", hashed_password="not-a-real-hash")
        session.add(user)
        session.flush()
        session.execute(
            text(
                """INSERT INTO assistant_conversations
                (id, user_id, question, answer, explanation, limitations,
                 professional_care, caution, sources_json, retrieval_status,
                 generation, created_at, common_causes_json, self_care_json,
                 warning_signs_json, follow_up_questions_json, retrieval_mode,
                 live_search_status)
                VALUES (:id, :user_id, :question, :answer, '', '', '', '', '[]',
                        'local', 'extractive', '2026-01-02 03:04:05', '[]', '[]',
                        '[]', '[]', 'local_only', 'disabled')"""
            ),
            {
                "id": conversation_id,
                "user_id": user.id,
                "question": "A legacy question",
                "answer": "A legacy answer",
            },
        )
        session.execute(
            text(
                """CREATE TABLE assistant_messages (
                    id VARCHAR(36) PRIMARY KEY,
                    conversation_id VARCHAR(36) NOT NULL REFERENCES assistant_conversations(id) ON DELETE CASCADE,
                    user_id VARCHAR(36) NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    turn_index INTEGER NOT NULL,
                    role VARCHAR(16) NOT NULL,
                    content TEXT NOT NULL,
                    response_json TEXT,
                    created_at DATETIME NOT NULL,
                    CONSTRAINT uq_assistant_message_turn_role UNIQUE (conversation_id, turn_index, role)
                )"""
            )
        )
        session.execute(
            text(
                """INSERT INTO assistant_messages
                (id, conversation_id, user_id, turn_index, role, content, response_json, created_at)
                VALUES ('existing-user-message', :conversation_id, :user_id, 1, 'user',
                        'A legacy question', NULL, '2026-01-02 03:04:05')"""
            ),
            {"conversation_id": conversation_id, "user_id": user.id},
        )
        session.commit()

    subprocess.run(
        [*cmd[:1], "upgrade", "head"] if alembic_exe.exists() else [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=REPOSITORY_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    inspector = inspect(partial_engine)
    columns = {column["name"]: column for column in inspector.get_columns("assistant_conversations")}
    with partial_engine.connect() as connection:
        conversation = (
            connection.execute(
                text(
                    "SELECT title, context_json, turn_count, created_at, updated_at "
                    "FROM assistant_conversations WHERE id = :id"
                ),
                {"id": conversation_id},
            )
            .mappings()
            .one()
        )
        messages = (
            connection.execute(
                text("SELECT role, content FROM assistant_messages WHERE conversation_id = :id ORDER BY role"),
                {"id": conversation_id},
            )
            .mappings()
            .all()
        )
        revision = connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()

    assert conversation["title"] == "A legacy question"
    assert conversation["context_json"] == "{}"
    assert conversation["turn_count"] == 1
    assert conversation["updated_at"] == conversation["created_at"]
    assert columns["updated_at"]["nullable"] is False
    assert {(message["role"], message["content"]) for message in messages} == {
        ("user", "A legacy question"),
        ("assistant", "A legacy answer"),
    }
    assert len(messages) == 2
    assert revision == "0006_assistant_threads"
    assert "ix_assistant_messages_conversation_id" in {
        index["name"] for index in inspector.get_indexes("assistant_messages")
    }
    assert len(inspector.get_foreign_keys("assistant_messages")) == 2
    partial_engine.dispose()


def test_new_tables_compile_for_postgresql_dialect():
    ddl = {
        table.name: str(CreateTable(table).compile(dialect=postgresql.dialect()))
        for table in Base.metadata.sorted_tables
    }
    for table_name in (
        UserPreference.__tablename__,
        ProviderInteraction.__tablename__,
        RevokedToken.__tablename__,
    ):
        assert table_name in ddl
    assert "preferred_specialties_json" in ddl["user_preferences"]
    assert "interaction_type" in ddl["provider_interactions"]
    assert "jti" in ddl["revoked_tokens"]


def test_psycopg3_postgresql_url_can_initialize_engine():
    legacy_engine = create_engine(
        "postgresql+psycopg://user:password@localhost/healthwise"
    )
    try:
        assert legacy_engine.dialect.name == "postgresql"
        assert legacy_engine.dialect.driver == "psycopg"
    finally:
        legacy_engine.dispose()
