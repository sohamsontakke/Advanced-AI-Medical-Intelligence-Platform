from datetime import datetime

from pydantic import BaseModel


class PredictionResponse(BaseModel):
    id: int
    predicted_class_name: str
    confidence: float
    confidence_scores: dict[str, float]
    gradcam_image_url: str
    uploaded_image_url: str
    llm_report: str | None
    created_at: datetime

    class Config:
        from_attributes = True


class HistoryItem(BaseModel):
    id: int
    original_filename: str
    predicted_class_name: str
    confidence: float
    created_at: datetime
    uploaded_image_url: str
    gradcam_image_url: str

    class Config:
        from_attributes = True


class HistoryDetail(PredictionResponse):
    pass
