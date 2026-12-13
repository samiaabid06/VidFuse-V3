"""create video_analysis table

Revision ID: b7d41c2f9a10
Revises: e6121ae72a9a
Create Date: 2026-12-12 21:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'b7d41c2f9a10'
down_revision: Union[str, Sequence[str], None] = 'e6121ae72a9a'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table('video_analysis',
    sa.Column('video_id', sa.String(length=32), nullable=False),
    sa.Column('status', sa.String(length=16), nullable=False),
    sa.Column('stage', sa.String(length=50), nullable=True),
    sa.Column('error_message', sa.Text(), nullable=True),
    sa.Column('attempts', sa.Integer(), nullable=False),
    sa.Column('worker_id', sa.String(length=100), nullable=True),
    sa.Column('heartbeat_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('started_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('finished_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('scoring_method', sa.String(length=20), nullable=True),
    sa.Column('transcript_status', sa.String(length=20), nullable=True),
    sa.Column('transcript_language', sa.String(length=20), nullable=True),
    sa.Column('summary_text', sa.Text(), nullable=True),
    sa.Column('summary_note', sa.Text(), nullable=True),
    sa.Column('moments', sa.JSON(), nullable=True),
    sa.Column('highlight_duration_seconds', sa.Float(), nullable=True),
    sa.Column('warnings', sa.JSON(), nullable=True),
    sa.Column('artifacts_key', sa.String(length=255), nullable=True),
    sa.Column('extractor', sa.JSON(), nullable=True),
    sa.CheckConstraint("status IN ('queued', 'processing', 'completed', 'failed')", name='ck_video_analysis_status'),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('video_id')
    )
    op.create_index('ix_video_analysis_status_created_at', 'video_analysis', ['status', 'created_at'], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index('ix_video_analysis_status_created_at', table_name='video_analysis')
    op.drop_table('video_analysis')
