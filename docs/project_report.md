# Advanced AI Medical Intelligence Platform
## OsteoLens — Knee Osteoarthritis Severity Grading

**Author:** Soham Sontakke
**Submitted for:** AI/ML Engineer Technical Evaluation
**Date:** 07-26-2026
**GitHub Repository:** https://github.com/sohamsontakke/Advanced-AI-Medical-Intelligence-Platform
**Live Deployment (Frontend):** https://advanced-ai-medical-intelligence-pl-ruby.vercel.app/
**Live Deployment (Backend / API docs):** https://advanced-ai-medical-intelligence-platform-lpn1.onrender.com/docs

---

## 1. Problem Statement

Knee osteoarthritis (OA) is graded clinically using the Kellgren-Lawrence
(KL) scale, an ordinal 5-point scale (0 = no OA, 4 = severe OA) based on
radiographic features: joint space narrowing, osteophyte formation, and
subchondral sclerosis. Manual grading is time-consuming and shows
measurable inter-observer variability between radiologists.

This project builds an end-to-end AI system that:
1. Predicts the KL grade from a knee X-ray using a CNN.
2. Explains the prediction visually using Grad-CAM.
3. Drafts a structured preliminary report using an LLM.
4. Exposes all of this via a REST API with persistent history and a web UI.

This task was deliberately chosen over the far more common pneumonia/chest
X-ray classification exercise: it is a 5-class ordinal, imbalanced problem
with subtle inter-class visual differences, making both the modeling and
the explainability work meaningfully harder and more clinically realistic.

---

## 2. Dataset

- **Source**: Knee Osteoarthritis Dataset with Severity Grading (Kaggle),
  digitized knee X-rays labeled 0-4 per the KL scale.
- **Splits**: train / val / test (see `training/train_colab.ipynb`).
- **Class distribution**: [fill in actual counts per class after download]
- **Preprocessing**: resize to 224×224, grayscale→3-channel replication
  (X-rays are single channel; ImageNet-pretrained backbones expect 3),
  ImageNet mean/std normalization, light augmentation (flip, rotation,
  color jitter) on the training split only.

---

## 3. Model Architecture

- **Backbone**: EfficientNet-B0, ImageNet-pretrained, fine-tuned end-to-end.
- **Head**: Dropout(0.3) → Linear(1280→256) → ReLU → Dropout(0.2) →
  Linear(256→5).
- **Loss**: Cross-entropy with inverse-frequency class weights to counter
  KL-grade imbalance (severe cases are rare).
- **Optimizer**: AdamW, lr=3e-4, weight decay 1e-4, `ReduceLROnPlateau`
  scheduler on validation loss.
- **Training**: [fill in] epochs, batch size 32, best checkpoint selected
  by validation accuracy.

### Results
                    precision    recall  f1-score   support

  Grade 0 - Normal       0.74      0.86      0.79       639
Grade 1 - Doubtful       0.35      0.40      0.38       296
 Grade 2 - Minimal       0.77      0.51      0.62       447
Grade 3 - Moderate       0.81      0.83      0.82       223
  Grade 4 - Severe       0.95      0.78      0.86        51

          accuracy                           0.68      1656
         macro avg       0.72      0.68      0.69      1656
      weighted avg       0.69      0.68      0.68      1656

Confusion matrix:
[[551  76  12   0   0]
 [140 119  32   5   0]
 [ 56 134 230  27   0]
 [  1   8  26 186   2]
 [  0   0   0  11  40]]


## 4. Explainable AI — Grad-CAM

Grad-CAM (Selvaraju et al., 2017) is implemented from scratch using PyTorch
forward/backward hooks on the final convolutional block of EfficientNet-B0
(`backend/app/ml/gradcam.py`), rather than relying on an external XAI
library. This makes the following pipeline fully auditable:

1. Forward pass captures activations at the target layer.
2. Backward pass (w.r.t. the predicted class logit) captures gradients at
   that same layer.
3. Channel-wise gradients are global-average-pooled into importance
   weights, which weight the corresponding activation maps.
4. The weighted sum is ReLU'd and normalized to produce a class activation
   heatmap, which is upsampled and overlaid on the original radiograph.

This lets a clinician visually verify that the model's decision is driven
by joint-space and osteophyte regions rather than spurious image artifacts
— an important trust and safety check for any medical imaging model.

---

## 5. LLM Integration

Groq's `llama-3.3-70b-versatile` model is used as a **report-drafting**
layer downstream of the CNN prediction (`backend/app/ml/llm_report.py`).
The LLM never makes the classification decision — it receives the
predicted grade and full confidence distribution and is constrained by a
system prompt to:
- Use correct KL-scale terminology.
- Describe findings consistent with the predicted grade.
- Reference the Grad-CAM attention region.
- Always include an explicit non-diagnostic disclaimer.

Groq was chosen for its low-latency inference, keeping the end-to-end
request (CNN inference + Grad-CAM + LLM report) fast enough for an
interactive web UI.

---

## 6. System Design

- **API**: FastAPI, with routers separated by concern (`predict`,
  `history`). Pydantic schemas decouple the DB model from the API contract.
- **Database**: SQLAlchemy ORM against SQLite for local development,
  swappable to PostgreSQL via `DATABASE_URL` with zero code changes.
- **Frontend**: React (Vite), a small hand-built design system (no UI
  framework) themed around radiograph/clinical dial visuals, including a
  custom SVG severity gauge and Grad-CAM before/after comparison.
- **Containerization**: separate Dockerfiles for backend (Python/FastAPI)
  and frontend (Node build → nginx), orchestrated with docker-compose.

---

## 7. Limitations & Future Work

- Trained on a single public dataset; generalization to other X-ray
  machines/populations is unverified.
- KL grading is inherently subjective even among human radiologists;
  reported accuracy should be read against inter-rater agreement, not 100%.
- Future work: ensemble models, uncertainty estimation (e.g. MC dropout),
  DICOM ingestion instead of JPEG/PNG, authentication for multi-user
  deployments.

---

## 8. Disclaimer

This system is a technical/educational project and is **not** a certified
medical device. It must not be used for real clinical diagnosis or
treatment decisions.
