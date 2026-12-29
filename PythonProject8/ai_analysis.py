import streamlit as st
import os
import json
import time
import base64
from pathlib import Path
from io import BytesIO
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image
import numpy as np

# ==========================================
# LOAD ENVIRONMENT VARIABLES
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

# ==========================================
# GROQ CLIENT
# ==========================================
def get_groq_client():
    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Check your Streamlit Secrets or .env file."
        )

    return OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1"
    )

# ==========================================
# IMAGE ENCODING FOR VISION
# ==========================================
def encode_image_to_base64(image_array_or_pil):
    """Convert numpy RGB array or PIL Image to base64 JPEG string."""
    if isinstance(image_array_or_pil, np.ndarray):
        img = Image.fromarray(image_array_or_pil.astype(np.uint8))
    else:
        img = image_array_or_pil

    buffered = BytesIO()
    img.save(buffered, format="JPEG", quality=85)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

# ==========================================
# GENERATE POSTURE REPORT (FINAL VERSION)
# ==========================================
def generate_posture_report(measurements, original_image=None):
    client = get_groq_client()

    model = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
    body_position = measurements.get("body_position", "unknown")

    text_prompt = f"""
You are an AI assistant that explains human posture measurements in clear and understandable language.

The system has detected that the person is approximately in this position: **{body_position.upper()}**.

Here are the specific problems the system found:
{json.dumps(measurements.get("detected_issues", []), indent=2)}

MEASUREMENTS:
{json.dumps(measurements, indent=2)}

Generate a detailed report with these sections:

1. OVERALL POSTURE ASSESSMENT
   - Potentially good
   - Potentially needs improvement
   - Insufficient information

2. DETECTED BODY POSITION
   Clearly state the position (Standing / Sitting / Squatting / etc.)

3. WHAT IS WRONG (MOST IMPORTANT SECTION)
   List every detected issue in simple language.
   Explain what body part is in wrong position and why it is a problem.

4. BODY ALIGNMENT DETAILS
   Explain the measured joint angles and alignment.

5. POSITIVE OBSERVATIONS
   Mention what looks good.

6. IMPROVEMENT SUGGESTIONS
   Give clear, practical advice to correct each wrong position.
   Make the advice specific to the current body position ({body_position}).

7. POSSIBLE FUTURE CONCERNS
   What can happen if these issues continue for a long time.

8. MEASUREMENT LIMITATIONS
   Mention the limitations of using only one photo.

IMPORTANT RULES:
- Focus strongly on "What is Wrong".
- Never invent problems that are not supported by the data.
- Do not diagnose any medical condition.
- Use simple language.
- Write with clear headings and bullet points.
"""

    content = [{"type": "text", "text": text_prompt}]

    if original_image is not None:
        try:
            b64 = encode_image_to_base64(original_image)
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{b64}"
                }
            })
        except Exception as e:
            print(f"Could not encode image: {e}")

    response = None
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a careful posture analysis assistant. "
                            "Follow all measurement limitations and safety instructions. "
                            "Use both the numerical measurements and the visual appearance "
                            "of the person in the image when available."
                        )
                    },
                    {
                        "role": "user",
                        "content": content
                    }
                ],
                temperature=0.3,
                max_tokens=3500
            )
            break
        except Exception as e:
            error_message = str(e).upper()
            if any(code in error_message for code in ["503", "502", "500", "UNAVAILABLE"]):
                if attempt < 2:
                    wait_time = 3 * (attempt + 1)
                    print(f"Groq temporarily unavailable. Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    raise RuntimeError("Groq server is temporarily unavailable.") from e
            else:
                raise

    if response is None or not response.choices or not response.choices[0].message.content:
        raise RuntimeError("Groq returned an empty response.")

    return response.choices[0].message.content
