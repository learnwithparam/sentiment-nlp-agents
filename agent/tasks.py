"""
Task functions for the Sentiment NLP Agent.

Each task is a focused LLM call with a structured prompt that returns JSON.
We parse the JSON defensively so that minor formatting issues from the model
don't crash the entire pipeline.
"""

from __future__ import annotations

import json
import re
from typing import Any

from utils.llm_provider import get_llm_provider

_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = get_llm_provider()
    return _llm


def _extract_json(raw: str) -> Any:
    """Pull the first JSON object or array out of the model's response."""
    if not raw:
        raise ValueError("Empty response from LLM")

    # Strip markdown fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", raw, re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))

    # Try plain parse first
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Greedy scan for first balanced JSON value
    match = re.search(r"(\{.*\}|\[.*\])", raw, re.DOTALL)
    if not match:
        raise ValueError(f"Could not find JSON in response: {raw[:200]}")
    return json.loads(match.group(1))


async def _ask(prompt: str, max_tokens: int = 400) -> str:
    llm = _get_llm()
    return await llm.generate_text(prompt, temperature=0.2, max_tokens=max_tokens)


async def classify_sentiment(text: str) -> dict:
    """Return {label, score, rationale}."""
    prompt = f"""You are a sentiment classifier. Analyze the following text and
respond with ONLY a JSON object in this exact shape (no prose, no markdown):

{{"label": "positive" | "negative" | "neutral",
  "score": number between -1.0 and 1.0,
  "rationale": "one short sentence"}}

Text to analyze:
\"\"\"{text}\"\"\"
"""
    raw = await _ask(prompt, max_tokens=200)
    data = _extract_json(raw)
    label = str(data.get("label", "neutral")).lower()
    if label not in ("positive", "negative", "neutral"):
        label = "neutral"
    try:
        score = float(data.get("score", 0.0))
    except (TypeError, ValueError):
        score = 0.0
    score = max(-1.0, min(1.0, score))
    return {"label": label, "score": score, "rationale": data.get("rationale")}


async def extract_entities(text: str) -> list:
    """Return list of {text, type}."""
    prompt = f"""Extract named entities from the following text. Respond with ONLY
a JSON array (no prose, no markdown). Each item must have:
  - "text": the entity span verbatim from the text
  - "type": one of PERSON, ORG, LOCATION, PRODUCT, EVENT, DATE, OTHER

If there are no entities, return an empty array [].

Text:
\"\"\"{text}\"\"\"
"""
    raw = await _ask(prompt, max_tokens=400)
    data = _extract_json(raw)
    if not isinstance(data, list):
        return []
    out = []
    for item in data:
        if isinstance(item, dict) and "text" in item:
            out.append({"text": str(item["text"]), "type": str(item.get("type", "OTHER")).upper()})
    return out


async def extract_keywords(text: str) -> list:
    """Return a list of the most salient keywords/phrases."""
    prompt = f"""Extract the 5 to 10 most salient keywords or short key phrases
from the text. Respond with ONLY a JSON array of strings (no prose, no markdown).

Text:
\"\"\"{text}\"\"\"
"""
    raw = await _ask(prompt, max_tokens=300)
    data = _extract_json(raw)
    if not isinstance(data, list):
        return []
    return [str(k).strip() for k in data if str(k).strip()]


async def summarize(text: str) -> str:
    """Return a one or two sentence summary."""
    prompt = f"""Summarize the following text in 1-2 clear sentences. Respond with
ONLY the summary text itself. No preamble, no quotes, no markdown.

Text:
\"\"\"{text}\"\"\"
"""
    raw = await _ask(prompt, max_tokens=300)
    return raw.strip().strip('"').strip()


async def detect_emotion(text: str) -> dict:
    """Return {primary, confidence}."""
    prompt = f"""Detect the dominant emotion in the following text. Respond with
ONLY a JSON object (no prose, no markdown) of shape:

{{"primary": one of "joy", "anger", "sadness", "fear", "surprise", "disgust", "neutral",
  "confidence": number between 0.0 and 1.0}}

Text:
\"\"\"{text}\"\"\"
"""
    raw = await _ask(prompt, max_tokens=150)
    data = _extract_json(raw)
    primary = str(data.get("primary", "neutral")).lower()
    allowed = {"joy", "anger", "sadness", "fear", "surprise", "disgust", "neutral"}
    if primary not in allowed:
        primary = "neutral"
    try:
        confidence = float(data.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = max(0.0, min(1.0, confidence))
    return {"primary": primary, "confidence": confidence}


TASK_REGISTRY = {
    "sentiment": classify_sentiment,
    "entities": extract_entities,
    "keywords": extract_keywords,
    "summary": summarize,
    "emotion": detect_emotion,
}
