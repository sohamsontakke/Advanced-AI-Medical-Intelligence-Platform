from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app import config
from app.database import Base, engine
from app.routers import history, predict

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Knee OA Severity Grading Platform",
    description=(
        "AI-assisted knee osteoarthritis severity grading (KL 0-4) from X-rays, "
        "with Grad-CAM explainability and LLM-generated preliminary reports."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/api/media/uploads", StaticFiles(directory=str(config.UPLOAD_DIR)), name="uploads")
app.mount("/api/media/gradcam", StaticFiles(directory=str(config.GRADCAM_DIR)), name="gradcam")

app.include_router(predict.router)
app.include_router(history.router)


@app.get("/api/health")
def health():
    return {"status": "ok", "model_arch": config.MODEL_ARCH, "classes": config.CLASS_NAMES}
