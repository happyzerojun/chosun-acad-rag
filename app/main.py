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
                 top_k=settings.top_k, tau=settings.refuse_cos_tau, timeout_s=10.0, decompose=True)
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


@app.get("/trace/{query_id}")
def trace(query_id: int) -> dict:
    """'답을 찾은 과정': DB에 이미 저장된 값만 보여 준다(파일명만, 절대 경로·키 없음)."""
    with _lock:
        c = conn()
        a = c.execute("SELECT * FROM answers WHERE query_id = ?", (query_id,)).fetchone()
        if a is None:
            raise HTTPException(status_code=404, detail="기록이 없습니다")
        rows = c.execute(
            """SELECT r.rank, r.method, r.dense_cos, r.cited_marker, d.path AS doc, ch.line_start, ch.line_end,
                      ch.page_start, ch.page_end
               FROM retrievals r JOIN chunks ch ON ch.id = r.chunk_id JOIN documents d ON d.id = ch.document_id
               WHERE r.query_id = ? ORDER BY r.rank""", (query_id,)).fetchall()
        tools = c.execute(
            """SELECT t.tool_name, t.args_json, d.path AS doc FROM tool_calls t
               LEFT JOIN documents d ON d.id = t.source_document_id WHERE t.query_id = ?""", (query_id,)).fetchall()
        route = c.execute("SELECT predicted_qtype FROM queries WHERE id = ?", (query_id,)).fetchone()[0]
        dec = c.execute("SELECT * FROM decompositions WHERE query_id = ?", (query_id,)).fetchone()
    cos1 = rows[0]["dense_cos"] if rows else None
    tau = settings.refuse_cos_tau
    reason = a["refuse_reason"]
    import json as _json
    return {
        "route": route,
        "decomposition": None if dec is None else {
            "sub_questions": _json.loads(dec["sub_questions_json"]), "calls": _json.loads(dec["calls_json"]),
            "input_tokens": dec["input_tokens"], "output_tokens": dec["output_tokens"]},
        "retrieval": {
            "engine": "AutoRAG Agent lite retrieve" if settings.retriever == "agent_cli" else f"AutoRAG Agent MinSync {settings.method}",
            "method": rows[0]["method"] if rows else None,
            "retrieval_ms": a["retrieval_ms"],
            "depth": len(rows),
            "top": [{"rank": r["rank"], "doc": r["doc"], "line_start": r["line_start"], "line_end": r["line_end"],
                     "page_start": r["page_start"], "page_end": r["page_end"]} for r in rows[:3]],
        },
        "generation": {"model": a["model"], "input_tokens": a["input_tokens"], "output_tokens": a["output_tokens"],
                       "latency_ms": a["latency_ms"], "error_code": a["error_code"]},
        "guards": {
            "cos1": cos1, "tau": tau,
            "low_cos": reason == "low_cos",
            "not_found": reason == "not_found",
            "citation_ok": None if reason in ("not_found", "upstream_error", "low_cos") or a["model"] is None else reason != "bad_citation",
            "cited": [r["rank"] for r in rows if r["cited_marker"]],
            "tools": [{"tool": t["tool_name"], "args": t["args_json"], "doc": t["doc"]} for t in tools],
            "refused": bool(a["refused"]), "refuse_reason": reason,
        },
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


@app.get("/grad-table")
def grad_table() -> dict:
    """공개 졸업이수최소학점표(CSV) 전체. '내 정보' 계산은 브라우저에서 하고 개인 값은 서버로 받지 않는다."""
    from app import tools
    keep = ("admission_year", "college", "unit", "condition", "min_total_credits", "liberal_credits",
            "single_major_credits", "single_residual_credits", "dual_main_major_credits", "dual_second_major_credits")
    return {"title": "졸업이수최소학점표(입학년도별, CSV)", "doc": "B01_졸업이수최소학점표_본문.md",
            "url": "https://acguide.chosun.ac.kr/acguide/9247/subview.do",
            "rows": [{k: r[k] for k in keep} for r in tools.grad_rows()]}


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
