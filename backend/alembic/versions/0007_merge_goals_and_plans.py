"""Join the account goals and subscription plan migrations.

main added 0006_account_goals while this branch already had its own merge
revision, so the history has two heads here. This empty revision joins them.

Revision ID: 0007_merge_goals_and_plans
Revises: 0006_account_goals, 0006_merge_resets_and_plans
Create Date: 2026-11-30

"""
from typing import Sequence, Union

revision: str = "0007_merge_goals_and_plans"
down_revision: Union[str, Sequence[str], None] = ("0006_account_goals", "0006_merge_resets_and_plans")
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
