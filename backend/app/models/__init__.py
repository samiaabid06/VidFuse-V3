"""Import every model here so Alembic and `Base.metadata` see all tables."""

from app.models.job import Job
from app.models.user import User
from app.models.video import Video
from app.models.video_analysis import VideoAnalysis
from app.models.video_media import VideoMedia

__all__ = ["Job", "User", "Video", "VideoAnalysis", "VideoMedia"]
