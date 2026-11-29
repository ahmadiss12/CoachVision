"""Join the password reset and subscription plan migrations.

main added 0005_password_reset_codes while the plans work added
0005_subscription_plan; both follow 0004_chat_messages. This revision has
both as parents, so `alembic upgrade head` (run at startup) has one head.

Revision ID: 0006_merge_resets_and_plans
Revises: 0005_password_reset_codes, 0005_subscription_plan
Create Date: 2026-11-29

"""
from typing import Sequence, Union

revision: str = "0006_merge_resets_and_plans"
down_revision: Union[str, Sequence[str], None] = (
    "0005_password_reset_codes",
    "0005_subscription_plan",
)
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
