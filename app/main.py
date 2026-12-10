"""FastAPI 앱, 라우트."""

from fastapi import FastAPI

from app.config import settings

app = FastAPI(title="조선대 학사 도우미")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "qwen_key_loaded": settings.qwen_api_key is not None}
