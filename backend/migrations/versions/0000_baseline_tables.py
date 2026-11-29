import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

revision = "0000_baseline_tables"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    existing = set(inspect(bind).get_table_names())

    if "users" not in existing:
        op.create_table(
            "users",
            sa.Column("id", sa.String(length=36), primary_key=True),
            sa.Column("email", sa.String(length=255), nullable=False),
            sa.Column("full_name", sa.String(length=255), nullable=False),
            sa.Column("hashed_password", sa.String(length=255), nullable=False),
            sa.Column("role", sa.String(length=32), nullable=False, server_default="patient"),
            sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
            sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.func.current_timestamp()),
        )
        op.create_index("ix_users_email", "users", ["email"], unique=True)

    if "patient_profiles" not in existing:
        op.create_table(
            "patient_profiles",
            sa.Column("id", sa.String(length=36), primary_key=True),
            sa.Column("user_id", sa.String(length=36), sa.ForeignKey("users.id"), nullable=False, unique=True),
            sa.Column("age", sa.Integer(), nullable=True),
            sa.Column("sex", sa.String(length=32), nullable=True),
            sa.Column("location", sa.String(length=255), nullable=True),
            sa.Column("medical_history", sa.Text(), nullable=True),
            sa.Column("allergies", sa.Text(), nullable=True),
            sa.Column("preferences", sa.Text(), nullable=True),
            sa.Column("consent_research", sa.Boolean(), nullable=False, server_default=sa.false()),
        )

    if "providers" not in existing:
        op.create_table(
            "providers",
            sa.Column("id", sa.String(length=36), primary_key=True),
            sa.Column("name", sa.String(length=255), nullable=False),
            sa.Column("specialty", sa.String(length=100), nullable=False),
            sa.Column("location", sa.String(length=255), nullable=False),
            sa.Column("consultation_type", sa.String(length=32), nullable=False),
            sa.Column("is_demo", sa.Boolean(), nullable=False, server_default=sa.true()),
            sa.Column("availability_score", sa.Float(), nullable=False, server_default="0.5"),
        )
        op.create_index("ix_providers_specialty", "providers", ["specialty"])
        op.create_index("ix_providers_location", "providers", ["location"])

    if "symptom_assessments" not in existing:
        op.create_table(
            "symptom_assessments",
            sa.Column("id", sa.String(length=36), primary_key=True),
            sa.Column("user_id", sa.String(length=36), sa.ForeignKey("users.id"), nullable=False),
            sa.Column("description", sa.Text(), nullable=False),
            sa.Column("duration", sa.String(length=64), nullable=True),
            sa.Column("severity", sa.String(length=32), nullable=True),
            sa.Column("is_emergency", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("result_json", sa.Text(), nullable=False),
            sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.func.current_timestamp()),
        )
        op.create_index("ix_symptom_assessments_user_id", "symptom_assessments", ["user_id"])

    if "recommendations" not in existing:
        op.create_table(
            "recommendations",
            sa.Column("id", sa.String(length=36), primary_key=True),
            sa.Column("user_id", sa.String(length=36), sa.ForeignKey("users.id"), nullable=False),
            sa.Column("assessment_id", sa.String(length=36), nullable=True),
            sa.Column("result_json", sa.Text(), nullable=False),
            sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.func.current_timestamp()),
        )
        op.create_index("ix_recommendations_user_id", "recommendations", ["user_id"])

    if "feedback" not in existing:
        op.create_table(
            "feedback",
            sa.Column("id", sa.String(length=36), primary_key=True),
            sa.Column("recommendation_id", sa.String(length=36), sa.ForeignKey("recommendations.id"), nullable=False),
            sa.Column("useful", sa.Boolean(), nullable=False),
            sa.Column("comment", sa.Text(), nullable=True),
        )
        op.create_index("ix_feedback_recommendation_id", "feedback", ["recommendation_id"])


def downgrade() -> None:
    bind = op.get_bind()
    existing = set(inspect(bind).get_table_names())
    for table in ("feedback", "recommendations", "symptom_assessments", "providers", "patient_profiles", "users"):
        if table in existing:
            op.drop_table(table)
