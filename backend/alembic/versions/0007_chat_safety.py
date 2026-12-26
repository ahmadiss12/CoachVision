"""Chat blocking and moderation."""

import sqlalchemy as sa
from alembic import op

revision = "0007_chat_safety"
down_revision = "0006_account_goals"


def upgrade() -> None:
    op.add_column("users", sa.Column("chat_banned", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.add_column("chat_messages", sa.Column("removed_at", sa.DateTime(timezone=True)))
    op.create_table(
        "chat_blocks",
        sa.Column("blocker_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("blocked_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
    )
    op.create_table(
        "chat_reports",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("message_id", sa.Uuid(), sa.ForeignKey("chat_messages.id", ondelete="CASCADE"),
                  nullable=False, unique=True),
        sa.Column("reason", sa.String(500), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("chat_reports")
    op.drop_table("chat_blocks")
    op.drop_column("chat_messages", "removed_at")
    op.drop_column("users", "chat_banned")
