"""
Generates a structured, radiologist-style narrative report using the Groq API
(fast Llama inference) based on the CNN's prediction + Grad-CAM findings.

IMPORTANT: This is a decision-support / educational tool. The generated text
always includes a disclaimer and is never a substitute for a licensed
radiologist's read.
"""
from groq import Groq

from app import config

_client: Groq | None = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        if not config.GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Add it to your environment or .env file."
            )
        # Initialize with only api_key to avoid compatibility issues
        _client = Groq(api_key=config.GROQ_API_KEY)
    return _client


SYSTEM_PROMPT = """You are an AI assistant that drafts preliminary, educational \
radiology-style summaries for a knee osteoarthritis severity-grading tool. \
You are NOT a doctor and this is NOT a diagnosis. Always:
- Reference the Kellgren-Lawrence (KL) grading scale (0-4) explicitly.
- Describe findings in plain, structured clinical language (joint space narrowing,
  osteophyte formation, subchondral sclerosis) consistent with the predicted grade.
- Mention that Grad-CAM highlighted the regions the model focused on.
- Include a clear disclaimer that this is an AI-generated educational aid,
  not a clinical diagnosis, and a licensed radiologist/orthopedist must confirm.
- Keep it to 4 short paragraphs: Findings, Grad-CAM Interpretation,
  Suggested Next Steps, Disclaimer.
"""


def generate_report(predicted_class_name: str, confidence: float, confidence_scores: dict) -> str:
    client = _get_client()

    scores_str = ", ".join(f"{k}: {v*100:.1f}%" for k, v in confidence_scores.items())
    user_prompt = (
        f"Model prediction: {predicted_class_name}\n"
        f"Confidence in top prediction: {confidence*100:.1f}%\n"
        f"Full class probability distribution: {scores_str}\n\n"
        "Write the structured report now."
    )

    completion = client.chat.completions.create(
        model=config.GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.4,
        max_tokens=600,
    )
    return completion.choices[0].message.content
