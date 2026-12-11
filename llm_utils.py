"""
llm_utils.py — Reusable Gemini API wrapper for GenAI PR 1: Prompt Lab.
Uses the official google-genai SDK and python-dotenv.
Never prints or exposes GEMINI_API_KEY.
"""

import os
import re
import json
import time
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables from .env (if present)
load_dotenv()

DEFAULT_MODEL_ID = os.getenv("MODEL_ID", "gemini-3.5-flash-lite")
VALID_LABELS = {"positive", "neutral", "negative"}


def get_client() -> genai.Client:
    """Initialize and return a google-genai Client using GEMINI_API_KEY from .env."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError(
            "GEMINI_API_KEY is missing or still set to the placeholder. "
            "Create a .env file from .env.example and add your key from aistudio.google.com/apikey."
        )
    return genai.Client(api_key=api_key)


def call_gemini(
    prompt: str,
    model_id: str = DEFAULT_MODEL_ID,
    system_instruction: Optional[str] = None,
    temperature: Optional[float] = 0.2,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    max_output_tokens: Optional[int] = 256,
    stop_sequences: Optional[List[str]] = None,
    seed: Optional[int] = None,
    response_mime_type: Optional[str] = None,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> Dict[str, Any]:
    """
    Call Gemini API and return a structured dictionary with text, token counts,
    latency, and any API error message (useful for Task 5 rejected-parameter logging).
    """
    if not prompt or not str(prompt).strip():
        return {
            "ok": False,
            "text": "",
            "error": "Empty prompt provided.",
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "latency_s": 0.0,
            "model_id": model_id,
        }

    config_kwargs: Dict[str, Any] = {}
    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction
    if temperature is not None:
        config_kwargs["temperature"] = float(temperature)
    if top_p is not None:
        config_kwargs["top_p"] = float(top_p)
    if top_k is not None:
        config_kwargs["top_k"] = int(top_k)
    if max_output_tokens is not None:
        config_kwargs["max_output_tokens"] = int(max_output_tokens)
    if stop_sequences:
        config_kwargs["stop_sequences"] = stop_sequences
    if seed is not None:
        config_kwargs["seed"] = int(seed)
    if response_mime_type:
        config_kwargs["response_mime_type"] = response_mime_type

    config = types.GenerateContentConfig(**config_kwargs)

    client = get_client()
    last_error = None

    for attempt in range(1, max_retries + 1):
        start = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=model_id,
                contents=prompt,
                config=config,
            )
            elapsed = time.perf_counter() - start
            usage = getattr(response, "usage_metadata", None)
            in_tok = getattr(usage, "prompt_token_count", 0) or 0
            out_tok = getattr(usage, "candidates_token_count", 0) or 0
            tot_tok = getattr(usage, "total_token_count", in_tok + out_tok) or (in_tok + out_tok)

            return {
                "ok": True,
                "text": (response.text or "").strip(),
                "error": None,
                "input_tokens": int(in_tok),
                "output_tokens": int(out_tok),
                "total_tokens": int(tot_tok),
                "latency_s": round(elapsed, 3),
                "model_id": model_id,
            }
        except Exception as exc:
            elapsed = time.perf_counter() - start
            err_msg = str(exc)
            last_error = err_msg
            if any(code in err_msg for code in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")) and attempt < max_retries:
                time.sleep(retry_delay * attempt)
                continue
            return {
                "ok": False,
                "text": "",
                "error": err_msg,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "latency_s": round(elapsed, 3),
                "model_id": model_id,
            }

    return {
        "ok": False,
        "text": "",
        "error": last_error or "Unknown API error",
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "latency_s": 0.0,
        "model_id": model_id,
    }


# ---------------------------------------------------------------------------
# Prompt templates for Airline Tweet Sentiment Classification (Tasks 4 & 7)
# Few-shot examples are strictly OUTSIDE the 30 held-out test tweets.
# ---------------------------------------------------------------------------

FEW_SHOT_EXAMPLES = [
    ("Great crew on flight 402 today, landed 15 minutes early!", "positive"),
    ("Thank you @JetBlue for rebooking me so fast after the storm.", "positive"),
    ("My baggage is still missing after 48 hours and nobody answers the phone.", "negative"),
    ("Two hour tarmac delay with zero updates from the gate agent. Awful.", "negative"),
    ("What is the carry-on weight limit for economy flights to Chicago?", "neutral"),
    ("Flight 819 from Denver to Austin is scheduled to board at Gate B12.", "neutral"),
]


def build_tweet_prompt(
    tweet: str,
    technique: str = "Zero-shot",
    revised_v2: bool = False,
) -> Dict[str, Optional[str]]:
    """
    Build system_instruction + user prompt for a given prompting technique.
    Returns dict with keys: 'system_instruction', 'prompt', 'response_mime_type'.
    """
    clean_tweet = str(tweet).strip()
    sys_inst = None
    mime = None

    if technique == "Zero-shot":
        if revised_v2:
            prompt = (
                "Classify the sentiment of the following US airline tweet into exactly one label: "
                "positive, neutral, or negative.\n"
                "Rules:\n"
                "- Classify factual questions, schedule updates, or DM requests without complaint as neutral.\n"
                "- Watch for sarcasm (e.g., 'Thanks for losing my bag!' is negative).\n"
                "- Reply with ONLY the single lowercase word: positive, neutral, or negative.\n\n"
                f"Tweet: {clean_tweet}\nSentiment:"
            )
        else:
            prompt = (
                "Classify the sentiment of the following airline tweet as positive, neutral, or negative. "
                "Respond with only one word.\n\n"
                f"Tweet: {clean_tweet}\nSentiment:"
            )

    elif technique == "One-shot":
        ex_text, ex_label = FEW_SHOT_EXAMPLES[2]
        prompt = (
            "Classify the sentiment of the airline tweet as positive, neutral, or negative. "
            "Respond with only one word.\n\n"
            f"Tweet: {ex_text}\nSentiment: {ex_label}\n\n"
            f"Tweet: {clean_tweet}\nSentiment:"
        )

    elif technique == "Few-shot (6)":
        shots = "\n\n".join(f"Tweet: {t}\nSentiment: {lbl}" for t, lbl in FEW_SHOT_EXAMPLES)
        prompt = (
            "Classify the sentiment of each airline tweet as positive, neutral, or negative. "
            "Respond with only one word.\n\n"
            f"{shots}\n\n"
            f"Tweet: {clean_tweet}\nSentiment:"
        )

    elif technique == "Role + JSON":
        sys_inst = (
            "You are a senior airline customer-experience NLP analyst. "
            "You accurately distinguish genuine praise (positive), complaints or sarcasm (negative), "
            "and factual questions or neutral updates (neutral)."
        )
        mime = "application/json"
        prompt = (
            'Return ONLY valid JSON with keys "sentiment" (one of "positive", "neutral", "negative") '
            'and "reason" (one short sentence).\n\n'
            f"Tweet: {clean_tweet}"
        )

    elif technique == "Chain-of-Thought":
        prompt = (
            "Analyze the airline tweet step by step:\n"
            "1. Identify emotional cues, complaints, praise, or sarcasm.\n"
            "2. Decide if it is positive, neutral, or negative.\n"
            "3. End with a final line in the exact format: Final Sentiment: <positive|neutral|negative>\n\n"
            f"Tweet: {clean_tweet}"
        )

    else:
        prompt = clean_tweet

    return {
        "system_instruction": sys_inst,
        "prompt": prompt,
        "response_mime_type": mime,
    }


def parse_sentiment_label(raw_text: str, technique: str = "Zero-shot") -> str:
    """
    Extract normalized sentiment label ('positive', 'neutral', 'negative') or 'invalid'.
    """
    if not raw_text:
        return "invalid"
    text = raw_text.strip()

    if technique == "Role + JSON" or text.startswith("{") or "```json" in text.lower():
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
        try:
            obj = json.loads(cleaned)
            val = str(obj.get("sentiment", "")).strip().lower()
            if val in VALID_LABELS:
                return val
        except Exception:
            pass

    cot_match = re.search(r"final\s+sentiment\s*:\s*(positive|neutral|negative)", text, flags=re.IGNORECASE)
    if cot_match:
        return cot_match.group(1).lower()

    first_word = re.sub(r"[^a-z]", "", text.lower().split()[0]) if text.split() else ""
    if first_word in VALID_LABELS:
        return first_word

    matches = re.findall(r"\b(positive|neutral|negative)\b", text.lower())
    if matches:
        return matches[-1]

    return "invalid"
