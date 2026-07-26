# OsteoLens — Knee Osteoarthritis Severity Grading Platform

An end-to-end AI system that grades knee osteoarthritis severity from X-rays
using the **Kellgren-Lawrence (KL) scale (Grade 0–4)**, explains its
predictions with **Grad-CAM**, and generates a preliminary narrative report
using an **LLM (Groq / Llama 3.3)**.

This was built as a technical evaluation project covering: deep learning,
medical image analysis, explainable AI, LLM integration, REST API design,
database persistence, containerized deployment, and a React frontend.

---

## Why this task

Most portfolio projects in this space default to chest X-ray pneumonia
classification. This project instead targets **knee OA severity grading**,
a genuinely harder problem: it is a 5-class *ordinal* grading task (not
binary), classes are naturally imbalanced (severe cases are rarer), and
the clinical findings that separate adjacent grades (joint space narrowing,
osteophytes, sclerosis) are visually subtle — which makes the Grad-CAM
explainability step much more meaningful than "is there an opacity or not."

---

## Architecture

```
┌─────────────┐      REST/JSON       ┌───────────────────┐
│  React (Vite) │ ───────────────────▶ │  FastAPI backend   │
│  OsteoLens UI │ ◀─────────────────── │                    │
└─────────────┘                       │  ├─ EfficientNet-B0 │
                                       │  │   (KL 0-4)       │
                                       │  ├─ Grad-CAM        │
                                       │  ├─ Groq LLM report │
                                       │  └─ SQLite/Postgres │
                                       └───────────────────┘
```

**Request flow (`POST /api/predict`)**
1. Client uploads a knee X-ray image.
2. Backend preprocesses it (resize 224×224, grayscale→3ch, normalize).
3. EfficientNet-B0 predicts a KL grade + softmax confidence distribution.
4. Custom Grad-CAM (hook-based, no external XAI library) generates a
   class-activation heatmap from the last convolutional block and overlays
   it on the original image.
5. The prediction + confidence distribution is sent to Groq's Llama 3.3
   model with a constrained system prompt to draft a structured,
   disclaimer-carrying preliminary report.
6. Everything (images, prediction, confidence scores, report) is persisted
   to the database and returned to the client.

---

## Tech stack

| Layer | Choice |
|---|---|
| Deep Learning | PyTorch, EfficientNet-B0 (transfer learning) |
| Explainability | Custom Grad-CAM (forward/backward hooks) |
| LLM | Groq API — `llama-3.3-70b-versatile` |
| API | FastAPI + Pydantic |
| Database | SQLAlchemy ORM — SQLite (dev) / PostgreSQL (prod) |
| Frontend | React 18 + Vite, no CSS framework (hand-built design system) |
| Deployment | Docker + docker-compose; Render/Railway (API), Vercel/Netlify (frontend) |

---

## Repository layout

```
knee-oa-ai-platform/
├── backend/
│   ├── app/
│   │   ├── main.py            # FastAPI app + static mounts
│   │   ├── config.py          # env-driven configuration
│   │   ├── database.py        # SQLAlchemy engine/session
│   │   ├── models.py          # PredictionRecord ORM model
│   │   ├── schemas.py         # Pydantic response models
│   │   ├── ml/
│   │   │   ├── model.py       # EfficientNet-B0 architecture + loader
│   │   │   ├── gradcam.py     # Grad-CAM implementation
│   │   │   ├── predict.py     # inference pipeline
│   │   │   └── llm_report.py  # Groq LLM report generation
│   │   └── routers/
│   │       ├── predict.py     # POST /api/predict
│   │       └── history.py     # GET/DELETE /api/history
│   ├── saved_models/          # <- put your trained .pth here
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env.example
├── frontend/                  # React (Vite) app — "OsteoLens" UI
├── training/
│   └── train_colab.ipynb      # Colab notebook to train the model yourself
├── docker-compose.yml
└── docs/
    └── project_report.md      # source for the submitted PDF report
```

---

## Getting started

### 1. Train the model (Colab)
Open `training/train_colab.ipynb` in Google Colab (GPU runtime), download the
[Knee Osteoarthritis Dataset with Severity Grading](https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity)
via the Kaggle API cell, and run all cells. It saves
`knee_oa_effnet_b0.pth`. Copy it to `backend/saved_models/`.

### 2. Configure environment
```bash
cp backend/.env.example backend/.env
# edit backend/.env and set GROQ_API_KEY=<your key from console.groq.com>
```

### 3. Run locally (no Docker)
```bash
# backend
cd backend
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# frontend (new terminal)
cd frontend
npm install
npm run dev
```
Visit `http://localhost:5173`.

### 4. Run with Docker
```bash
cp backend/.env.example backend/.env   # set GROQ_API_KEY first
docker compose up --build
```
Frontend: `http://localhost:3000` · Backend docs: `http://localhost:8000/docs`

---

## API reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/predict` | Upload an image (`multipart/form-data`, field `file`); returns prediction + Grad-CAM URL + LLM report |
| `GET` | `/api/history?skip=0&limit=20` | Paginated prediction history |
| `GET` | `/api/history/{id}` | Full detail for one record |
| `DELETE` | `/api/history/{id}` | Delete a record |
| `GET` | `/api/health` | Health check |

Interactive OpenAPI docs are auto-served at `/docs`.

---

## Dataset & model notes

- **Dataset**: Knee Osteoarthritis Dataset with Severity Grading (Kaggle,
  based on Chen et al.), digital knee X-rays labeled with KL grades 0–4.
- **Class imbalance**: handled via inverse-frequency class weights in the
  loss function (see `train_colab.ipynb`).
- **Architecture choice**: EfficientNet-B0 was chosen over ResNet50 for a
  better accuracy/parameter-count trade-off on a moderately sized medical
  imaging dataset, reducing overfitting risk.
- Fill in your actual measured metrics here after training:
  - Test accuracy: `__%`
  - Macro F1: `__`
  - Per-class confusion matrix: see `docs/project_report.md`

---

## Explainable AI

Grad-CAM is implemented from scratch (`backend/app/ml/gradcam.py`) using
forward/backward hooks on the last convolutional block of EfficientNet-B0,
rather than an external XAI library — this keeps the exact mechanism
inspectable and citable in the project report (Selvaraju et al., 2017).

## LLM integration

The Groq API (`llama-3.3-70b-versatile`) is used purely as a **report
drafting** layer on top of the CNN's own prediction — it never makes the
classification decision itself. The system prompt constrains it to KL-scale
terminology and forces an explicit non-diagnostic disclaimer on every report.

## Safety & limitations

This is an educational/portfolio project, not a certified medical device.
Predictions and generated reports must not be used for real clinical
decision-making. The model's accuracy is bounded by the size and diversity
of its training dataset.

## License
MIT (or your preference) — update before publishing.
