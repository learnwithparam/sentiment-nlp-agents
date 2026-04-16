from pydantic import BaseModel, Field
from typing import List, Optional, Literal

"""
Data models for the Sentiment NLP Agent.

Each endpoint's request/response is validated through these Pydantic models.
The AnalyzeResponse is a union of optional task outputs so callers only pay
for the tasks they asked for.
"""

VALID_TASKS = {"sentiment", "entities", "keywords", "summary", "emotion"}


class AnalyzeRequest(BaseModel):
    """Request body for /sentiment/analyze and /sentiment/analyze/stream"""

    text: str = Field(
        ...,
        min_length=1,
        max_length=20000,
        description="The text to analyze.",
    )

    tasks: List[str] = Field(
        default_factory=lambda: ["sentiment", "entities", "keywords", "summary", "emotion"],
        description="Subset of: sentiment, entities, keywords, summary, emotion",
    )


class SentimentResult(BaseModel):
    label: Literal["positive", "negative", "neutral"]
    score: float = Field(..., ge=-1.0, le=1.0, description="Polarity score from -1 (negative) to +1 (positive)")
    rationale: Optional[str] = None


class Entity(BaseModel):
    text: str
    type: str = Field(..., description="e.g. PERSON, ORG, LOCATION, PRODUCT, EVENT, OTHER")


class EmotionResult(BaseModel):
    primary: str = Field(..., description="e.g. joy, anger, sadness, fear, surprise, disgust, neutral")
    confidence: float = Field(..., ge=0.0, le=1.0)


class AnalyzeResponse(BaseModel):
    text: str
    tasks: List[str]
    sentiment: Optional[SentimentResult] = None
    entities: Optional[List[Entity]] = None
    keywords: Optional[List[str]] = None
    summary: Optional[str] = None
    emotion: Optional[EmotionResult] = None
    errors: dict = Field(default_factory=dict, description="Map of task name to error message for any task that failed.")
