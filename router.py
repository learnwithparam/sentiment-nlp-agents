from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from models import AnalyzeRequest, AnalyzeResponse
from service import analyze, analyze_stream
from utils.llm_provider import get_provider_config

router = APIRouter(prefix="/sentiment", tags=["sentiment"])


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "sentiment-nlp-agents"}


@router.get("/provider-info")
async def provider_info():
    """Return which LLM provider is currently configured."""
    try:
        config = get_provider_config()
        return {"provider_name": config["provider_name"], "model": config["model"]}
    except Exception as e:
        return {"provider_name": "unknown", "model": "unknown", "error": str(e)}


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_text(request: AnalyzeRequest):
    """
    Run the requested NLP tasks against the input text.

    Accepts any subset of: sentiment, entities, keywords, summary, emotion.
    """
    return await analyze(request)


@router.post("/analyze/stream")
async def analyze_text_stream(request: AnalyzeRequest):
    """Stream per-task progress as Server-Sent Events."""
    return StreamingResponse(
        analyze_stream(request),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )
