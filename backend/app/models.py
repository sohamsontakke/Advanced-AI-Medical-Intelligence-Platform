from datetime import datetime, timezone, timedelta

from sqlalchemy import Column, DateTime, Float, Integer, String, Text

from app.database import Base


# IST timezone (UTC+5:30)
IST = timezone(timedelta(hours=5, minutes=30))


def get_ist_now():
    """Get current time in IST timezone"""
    return datetime.now(IST)


class PredictionRecord(Base):
    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, index=True)
    original_filename = Column(String, nullable=False)
    uploaded_image_path = Column(String, nullable=False)
    gradcam_image_path = Column(String, nullable=False)

    predicted_class_idx = Column(Integer, nullable=False)
    predicted_class_name = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    confidence_scores_json = Column(Text, nullable=False)  # JSON-encoded dict

    llm_report = Column(Text, nullable=True)
    created_at = Column(DateTime, default=get_ist_now, index=True)
