"""
Central configuration for the Knee OA Severity Grading platform.
All values are overridable via environment variables (see .env.example).
"""
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from .env file
load_dotenv(BASE_DIR / ".env")

# ---- Model ----
MODEL_PATH = os.getenv("MODEL_PATH", str(BASE_DIR / "saved_models" / "knee_oa_effnet_b0.pth"))
MODEL_ARCH = os.getenv("MODEL_ARCH", "efficientnet_b0")
NUM_CLASSES = 5  # KL Grade 0 (Normal) -> 4 (Severe)
IMG_SIZE = int(os.getenv("IMG_SIZE", 224))

CLASS_NAMES = [
    "Grade 0 - Normal",
    "Grade 1 - Doubtful",
    "Grade 2 - Minimal",
    "Grade 3 - Moderate",
    "Grade 4 - Severe",
]

DEVICE = os.getenv("DEVICE", "cpu")  # "cuda" if a GPU is available on the deployment host

# ---- Storage / static assets ----
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", str(BASE_DIR / "uploads")))
GRADCAM_DIR = Path(os.getenv("GRADCAM_DIR", str(BASE_DIR / "gradcam_outputs")))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

# ---- Database ----
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'knee_oa.db'}")

# ---- Groq LLM ----
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# ---- API ----
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:5173").split(",")
