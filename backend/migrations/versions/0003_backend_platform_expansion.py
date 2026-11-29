import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

revision = "0003_backend_platform_expansion"
down_revision = "0002_consent_and_integrity"
branch_labels = None
depends_on = None


def _column_names(bind, table_name: str) -> set[str]:
    return {col["name"] for col in inspect(bind).get_columns(table_name)}


def _index_names(bind, table_name: str) -> set[str]:
    return {idx["name"] for idx in inspect(bind).get_indexes(table_name)}


def upgrade() -> None:
    bind = op.get_bind()
    existing_tables = set(inspect(bind).get_table_names())

    user_cols = _column_names(bind, "users")
    with op.batch_alter_table("users") as batch_op:
        if "updated_at" not in user_cols:
            batch_op.add_column(sa.Column("updated_at", sa.DateTime(), nullable=True))
    if "ix_users_role" not in _index_names(bind, "users"):
        op.create_index("ix_users_role", "users", ["role"])

    profile_cols = _column_names(bind, "patient_profiles")
    if "updated_at" not in profile_cols:
        with op.batch_alter_table("patient_profiles") as batch_op:
            batch_op.add_column(sa.Column("updated_at", sa.DateTime(), nullable=True))

    provider_cols = _column_names(bind, "providers")
    with op.batch_alter_table("providers") as batch_op:
        if "languages" not in provider_cols:
            batch_op.add_column(sa.Column("languages", sa.Text(), nullable=True))
        if "experience_years" not in provider_cols:
            batch_op.add_column(sa.Column("experience_years", sa.Float(), nullable=True))
        if "consultation_fee_inr" not in provider_cols:
            batch_op.add_column(sa.Column("consultation_fee_inr", sa.Float(), nullable=True))
        if "availability_pattern" not in provider_cols:
            batch_op.add_column(sa.Column("availability_pattern", sa.String(length=64), nullable=True))
        if "description" not in provider_cols:
            batch_op.add_column(sa.Column("description", sa.Text(), nullable=True))
        if "is_active" not in provider_cols:
            batch_op.add_column(
                sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true())
            )
        if "created_at" not in provider_cols:
            batch_op.add_column(sa.Column("created_at", sa.DateTime(), nullable=True))
        if "updated_at" not in provider_cols:
            batch_op.add_column(sa.Column("updated_at", sa.DateTime(), nullable=True))

    provider_indexes = _index_names(bind, "providers")
    for idx_name, col_name in (
        ("ix_providers_name", "name"),
        ("ix_providers_consultation_type", "consultation_type"),
        ("ix_providers_consultation_fee_inr", "consultation_fee_inr"),
        ("ix_providers_is_active", "is_active"),
    ):
        if idx_name not in provider_indexes:
            op.create_index(idx_name, "providers", [col_name])

    rec_cols = _column_names(bind, "recommendations")
    with op.batch_alter_table("recommendations") as batch_op:
        if "requested_specialty" not in rec_cols:
            batch_op.add_column(sa.Column("requested_specialty", sa.String(length=100), nullable=True))
        if "strategy_used" not in rec_cols:
            batch_op.add_column(sa.Column("strategy_used", sa.String(length=64), nullable=True))
        if "is_emergency" not in rec_cols:
            batch_op.add_column(
                sa.Column("is_emergency", sa.Boolean(), nullable=False, server_default=sa.false())
            )

    rec_indexes = _index_names(bind, "recommendations")
    for idx_name, col_name in (
        ("ix_recommendations_requested_specialty", "requested_specialty"),
        ("ix_recommendations_strategy_used", "strategy_used"),
        ("ix_recommendations_created_at", "created_at"),
    ):
        if idx_name not in rec_indexes:
            op.create_index(idx_name, "recommendations", [col_name])

    feedback_cols = _column_names(bind, "feedback")
    if "created_at" not in feedback_cols:
        with op.batch_alter_table("feedback") as batch_op:
            batch_op.add_column(sa.Column("created_at", sa.DateTime(), nullable=True))

    if "revoked_tokens" not in existing_tables:
        op.create_table(
            "revoked_tokens",
            sa.Column("jti", sa.String(length=64), primary_key=True),
            sa.Column("user_id", sa.String(length=36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=True),
            sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_revoked_tokens_user_id", "revoked_tokens", ["user_id"])

    if "user_preferences" not in existing_tables:
        op.create_table(
            "user_preferences",
            sa.Column("id", sa.String(length=36), primary_key=True),
            sa.Column(
                "user_id",
                sa.String(length=36),
                sa.ForeignKey("users.id", ondelete="CASCADE"),
                nullable=False,
                unique=True,
            ),
            sa.Column("preferred_specialties_json", sa.Text(), nullable=False, server_default="[]"),
            sa.Column("preferred_locations_json", sa.Text(), nullable=False, server_default="[]"),
            sa.Column("preferred_consultation_types_json", sa.Text(), nullable=False, server_default="[]"),
            sa.Column("preferred_languages_json", sa.Text(), nullable=False, server_default="[]"),
            sa.Column("max_budget_inr", sa.Float(), nullable=True),
            sa.Column("min_experience_years", sa.Float(), nullable=True),
            sa.Column("preferred_availability", sa.String(length=64), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.func.current_timestamp()),
            sa.Column("updated_at", sa.DateTime(), nullable=False, server_default=sa.func.current_timestamp()),
            sa.CheckConstraint("max_budget_inr IS NULL OR max_budget_inr >= 0", name="ck_user_pref_budget_nonneg"),
            sa.CheckConstraint(
                "min_experience_years IS NULL OR min_experience_years >= 0",
                name="ck_user_pref_exp_nonneg",
            ),
        )
        op.create_index("ix_user_preferences_user_id", "user_preferences", ["user_id"])

    if "provider_interactions" not in existing_tables:
        op.create_table(
            "provider_interactions",
            sa.Column("id", sa.String(length=36), primary_key=True),
            sa.Column("user_id", sa.String(length=36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            sa.Column(
                "provider_id",
                sa.String(length=36),
                sa.ForeignKey("providers.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("interaction_type", sa.String(length=32), nullable=False),
            sa.Column("context_json", sa.Text(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.func.current_timestamp()),
        )
        op.create_index("ix_provider_interactions_user_id", "provider_interactions", ["user_id"])
        op.create_index("ix_provider_interactions_provider_id", "provider_interactions", ["provider_id"])
        op.create_index("ix_provider_interactions_interaction_type", "provider_interactions", ["interaction_type"])
        op.create_index("ix_provider_interactions_created_at", "provider_interactions", ["created_at"])
        op.create_index("ix_provider_interactions_user_created", "provider_interactions", ["user_id", "created_at"])
        op.create_index(
            "ix_provider_interactions_user_provider_type",
            "provider_interactions",
            ["user_id", "provider_id", "interaction_type"],
        )


def downgrade() -> None:
    bind = op.get_bind()
    existing_tables = set(inspect(bind).get_table_names())

    for table in ("provider_interactions", "user_preferences", "revoked_tokens"):
        if table in existing_tables:
            op.drop_table(table)

    with op.batch_alter_table("feedback") as batch_op:
        if "created_at" in _column_names(bind, "feedback"):
            batch_op.drop_column("created_at")

    rec_indexes = _index_names(bind, "recommendations")
    for idx_name in (
        "ix_recommendations_created_at",
        "ix_recommendations_strategy_used",
        "ix_recommendations_requested_specialty",
    ):
        if idx_name in rec_indexes:
            op.drop_index(idx_name, table_name="recommendations")

    rec_cols = _column_names(bind, "recommendations")
    with op.batch_alter_table("recommendations") as batch_op:
        for col_name in ("is_emergency", "strategy_used", "requested_specialty"):
            if col_name in rec_cols:
                batch_op.drop_column(col_name)

    provider_indexes = _index_names(bind, "providers")
    for idx_name in (
        "ix_providers_is_active",
        "ix_providers_consultation_fee_inr",
        "ix_providers_consultation_type",
        "ix_providers_name",
    ):
        if idx_name in provider_indexes:
            op.drop_index(idx_name, table_name="providers")

    provider_cols = _column_names(bind, "providers")
    with op.batch_alter_table("providers") as batch_op:
        for col_name in (
            "updated_at",
            "created_at",
            "is_active",
            "description",
            "availability_pattern",
            "consultation_fee_inr",
            "experience_years",
            "languages",
        ):
            if col_name in provider_cols:
                batch_op.drop_column(col_name)

    if "updated_at" in _column_names(bind, "patient_profiles"):
        with op.batch_alter_table("patient_profiles") as batch_op:
            batch_op.drop_column("updated_at")

    if "ix_users_role" in _index_names(bind, "users"):
        op.drop_index("ix_users_role", table_name="users")
    if "updated_at" in _column_names(bind, "users"):
        with op.batch_alter_table("users") as batch_op:
            batch_op.drop_column("updated_at")
