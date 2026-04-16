from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from router import router

app = FastAPI(
    title="Sentiment NLP Agents",
    description="Multi-tool NLP agent: sentiment, entities, keywords, summary, emotion",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/")
async def root():
    return {
        "service": "sentiment-nlp-agents",
        "docs": "/docs",
        "health": "/sentiment/health",
    }
