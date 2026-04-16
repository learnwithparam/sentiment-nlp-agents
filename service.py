"""
Service layer.

Wraps the agent graph and shapes results into the Pydantic response model.
Keeps the router thin.
"""

from __future__ import annotations

import json
from typing import AsyncGenerator

from agent.graph import run_agent, stream_agent
from models import AnalyzeRequest, AnalyzeResponse, Entity, EmotionResult, SentimentResult


async def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    raw = await run_agent(request.text, request.tasks)

    sentiment = None
    if "sentiment" in raw:
        s = raw["sentiment"]
        sentiment = SentimentResult(
            label=s.get("label", "neutral"),
            score=float(s.get("score", 0.0)),
            rationale=s.get("rationale"),
        )

    entities = None
    if "entities" in raw:
        entities = [Entity(text=e["text"], type=e.get("type", "OTHER")) for e in raw["entities"]]

    keywords = raw.get("keywords")

    summary = raw.get("summary")

    emotion = None
    if "emotion" in raw:
        em = raw["emotion"]
        emotion = EmotionResult(
            primary=em.get("primary", "neutral"),
            confidence=float(em.get("confidence", 0.5)),
        )

    return AnalyzeResponse(
        text=request.text,
        tasks=raw.get("tasks", request.tasks),
        sentiment=sentiment,
        entities=entities,
        keywords=keywords,
        summary=summary,
        emotion=emotion,
        errors=raw.get("errors", {}),
    )


async def analyze_stream(request: AnalyzeRequest) -> AsyncGenerator[str, None]:
    """Yield SSE-formatted progress events as the agent works through tasks."""
    async for event in stream_agent(request.text, request.tasks):
        yield f"data: {json.dumps(event)}\n\n"
