"""FastAPI 앱, 라우트."""

import threading

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse, Response
from pydantic import BaseModel

from app import voice
from app.config import ROOT, SCHOOL, settings
from app.db import connect
from app.pipeline import Config, answer
from app.retrieve import question_year

app = FastAPI(title="조선대 학사 도우미")
_lock = threading.Lock()  # SQLite 연결 하나를 요청 사이에 나눠 쓴다(로컬 데모 1인 기준)
_conn = None


class AskIn(BaseModel):
    question: str


def conn():
    global _conn
    if _conn is None:
        _conn = connect(shared=True)
    return _conn


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "qwen_key_loaded": settings.qwen_api_key is not None}


@app.get("/meta")
def meta() -> dict:
    # 화면 하단 표시용(검색·생성 출처). 키는 내보내지 않는다
    return {"model": settings.qwen_chat_model, "retriever": "AutoRAG Agent lite retrieve"}


@app.post("/ask")
def ask(body: AskIn) -> dict:
    # 서비스 검색 = Agent lite retrieve(RETRIEVER 기본 agent_cli), 장치 3개 on, Qwen 10초 타임아웃
    cfg = Config(retriever=settings.retriever, method=settings.method, guards=settings.guards,
                 top_k=settings.top_k, tau=settings.refuse_cos_tau, timeout_s=10.0)
    with _lock:
        r = answer(conn(), body.question.strip(), cfg, source="user")
    return {
        "query_id": r.query_id,
        "answer": r.answer,
        "route": r.route,
        "basis_year": question_year(body.question) or 2026,
        "sources": r.sources,
        "refused": r.refused,
        "refuse_reason": r.refuse_reason,
        "tokens": r.tokens,
        "latency_ms": round(r.latency_ms),
        "error_code": r.error_code,
    }


class TtsIn(BaseModel):
    text: str


class SttIn(BaseModel):
    audio: str  # data:audio/wav;base64,...


@app.post("/tts")
def tts(body: TtsIn) -> Response:
    try:
        wav = voice.tts(body.text)
    except voice.VoiceError as e:
        raise HTTPException(status_code=502, detail=str(e))
    return Response(content=wav, media_type="audio/wav", headers={"X-Voice-Engine": f"Qwen TTS ({voice.TTS_MODEL})"})


@app.post("/stt")
def stt(body: SttIn) -> dict:
    if len(body.audio) > 8_000_000:
        raise HTTPException(status_code=413, detail="녹음이 너무 깁니다")
    try:
        text = voice.stt(body.audio)
    except voice.VoiceError as e:
        raise HTTPException(status_code=502, detail=str(e))
    return {"text": text, "engine": f"Qwen ASR ({voice.ASR_MODEL})"}


@app.get("/eval/summary", response_class=PlainTextResponse)
def eval_summary() -> str:
    path = ROOT / "eval" / "results" / "summary.md"
    return path.read_text(encoding="utf-8") if path.exists() else "아직 측정 요약이 없습니다."


@app.get("/school")
def school() -> dict:
    # 화면이 읽는 학교 설정(config/school.json). 문서 폴더 경로는 화면에 필요 없어 빼고 보낸다
    return {k: v for k, v in SCHOOL.items() if k != "docs_dir"}


@app.get("/")
def index() -> FileResponse:
    # 가상 대학 홈페이지 + 챗봇 위젯
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/full")
def full() -> FileResponse:
    # 단독 질문 화면(영상 백업용)
    return FileResponse(ROOT / "web" / "full.html")
