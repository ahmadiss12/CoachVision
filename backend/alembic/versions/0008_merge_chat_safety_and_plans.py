"""Join the chat safety and subscription plan migrations.

0007_chat_safety is the same file on main and here, so a database that already
ran main's migrations upgrades cleanly. This empty revision joins the two heads.

Revision ID: 0008_merge_chat_and_plans
Revises: 0007_chat_safety, 0007_merge_goals_and_plans
Create Date: 2026-12-25

"""
from typing import Sequence, Union

revision: str = "0008_merge_chat_and_plans"
down_revision: Union[str, Sequence[str], None] = ("0007_chat_safety", "0007_merge_goals_and_plans")
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
