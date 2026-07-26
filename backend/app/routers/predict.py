import json
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app import config, models, schemas
from app.database import get_db
from app.ml.llm_report import generate_report
from app.ml.predict import run_inference

router = APIRouter(prefix="/api", tags=["prediction"])

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@router.post("/predict", response_model=schemas.PredictionResponse)
async def predict(file: UploadFile = File(...), db: Session = Depends(get_db)):
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Use jpg/png/bmp.")

    # Save uploaded image
    saved_name = f"upload_{uuid.uuid4().hex}{ext}"
    saved_path = config.UPLOAD_DIR / saved_name
    with open(saved_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = run_inference(str(saved_path))
    except Exception as e:
        raise HTTPException(500, f"Inference failed: {e}")

    # LLM report generation (non-fatal if Groq key missing/misconfigured)
    try:
        report_text = generate_report(
            result["predicted_class_name"], result["confidence"], result["confidence_scores"]
        )
    except Exception as e:
        report_text = (
            "LLM report unavailable (check GROQ_API_KEY configuration). "
            f"Error: {e}"
        )

    record = models.PredictionRecord(
        original_filename=file.filename,
        uploaded_image_path=str(saved_path),
        gradcam_image_path=result["gradcam_path"],
        predicted_class_idx=result["predicted_class_idx"],
        predicted_class_name=result["predicted_class_name"],
        confidence=result["confidence"],
        confidence_scores_json=json.dumps(result["confidence_scores"]),
        llm_report=report_text,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return schemas.PredictionResponse(
        id=record.id,
        predicted_class_name=record.predicted_class_name,
        confidence=record.confidence,
        confidence_scores=result["confidence_scores"],
        gradcam_image_url=f"/api/media/gradcam/{Path(record.gradcam_image_path).name}",
        uploaded_image_url=f"/api/media/uploads/{Path(record.uploaded_image_path).name}",
        llm_report=record.llm_report,
        created_at=record.created_at,
    )
