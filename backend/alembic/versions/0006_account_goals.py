"""Store training goals on the account.

Goals were kept only on the phone, so a new phone or a reinstall asked for
them again and coaches could not see them.

Revision ID: 0006_account_goals
Revises: 0005_password_reset_codes
Create Date: 2026-11-30

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0006_account_goals"
down_revision: Union[str, None] = "0005_password_reset_codes"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("users", sa.Column("target_weight_kg", sa.Numeric(6, 2), nullable=True))
    op.add_column("users", sa.Column("target_body_fat_percent", sa.Numeric(5, 2), nullable=True))
    op.add_column("users", sa.Column("weekly_workout_target", sa.Integer(), nullable=True))


def downgrade() -> None:
    op.drop_column("users", "weekly_workout_target")
    op.drop_column("users", "target_body_fat_percent")
    op.drop_column("users", "target_weight_kg")
