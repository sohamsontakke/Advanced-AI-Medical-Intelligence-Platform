import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app import models, schemas
from app.database import get_db

router = APIRouter(prefix="/api", tags=["history"])


@router.get("/history", response_model=list[schemas.HistoryItem])
def list_history(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    records = (
        db.query(models.PredictionRecord)
        .order_by(desc(models.PredictionRecord.created_at))
        .offset(skip)
        .limit(limit)
        .all()
    )
    return [
        schemas.HistoryItem(
            id=r.id,
            original_filename=r.original_filename,
            predicted_class_name=r.predicted_class_name,
            confidence=r.confidence,
            created_at=r.created_at,
            uploaded_image_url=f"/api/media/uploads/{Path(r.uploaded_image_path).name}",
            gradcam_image_url=f"/api/media/gradcam/{Path(r.gradcam_image_path).name}",
        )
        for r in records
    ]


@router.get("/history/{record_id}", response_model=schemas.HistoryDetail)
def get_history_item(record_id: int, db: Session = Depends(get_db)):
    r = db.query(models.PredictionRecord).filter(models.PredictionRecord.id == record_id).first()
    if not r:
        raise HTTPException(404, "Record not found")
    return schemas.HistoryDetail(
        id=r.id,
        predicted_class_name=r.predicted_class_name,
        confidence=r.confidence,
        confidence_scores=json.loads(r.confidence_scores_json),
        gradcam_image_url=f"/api/media/gradcam/{Path(r.gradcam_image_path).name}",
        uploaded_image_url=f"/api/media/uploads/{Path(r.uploaded_image_path).name}",
        llm_report=r.llm_report,
        created_at=r.created_at,
    )


@router.delete("/history/{record_id}")
def delete_history_item(record_id: int, db: Session = Depends(get_db)):
    r = db.query(models.PredictionRecord).filter(models.PredictionRecord.id == record_id).first()
    if not r:
        raise HTTPException(404, "Record not found")
    db.delete(r)
    db.commit()
    return {"status": "deleted", "id": record_id}
