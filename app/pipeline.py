"""질문 하나를 처리하는 공통 경로(/ask와 평가 러너가 같이 쓴다).

분류 → (장치 on이면 숫자형 표 조회) → 검색 10개 기록 → 상위 top_k로 생성 → 거절·인용 검증 → 저장.
거절 ①(bge-m3 코사인)은 생성 뒤에 판정해서, τ를 바꿔 다시 매길 때 생성을 다시 부르지 않는다.
"""

import json
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime

from app import generate as gen
from app.config import settings
from app.retrieve import Retrieval, search, store
from app.router import classify


@dataclass
class Config:
    retriever: str = settings.retriever
    method: str = settings.method
    guards: bool = settings.guards
    top_k: int = settings.top_k
    tau: float | None = settings.refuse_cos_tau
    depth: int = settings.retrieve_depth
    timeout_s: float = 10.0

    def as_dict(self) -> dict:
        return {"retriever": self.retriever, "method": self.method, "guards": "on" if self.guards else "off",
                "top_k": self.top_k, "tau": self.tau, "depth": self.depth}


@dataclass
class Result:
    query_id: int
    route: str
    answer: str
    refused: bool
    refuse_reason: str | None
    error_code: str | None
    sources: list[dict] = field(default_factory=list)
    tokens: dict = field(default_factory=dict)
    latency_ms: float = 0.0
    retrieval_ms: float | None = None
    rank1_cos: float | None = None


def _hits(conn: sqlite3.Connection, query_id: int) -> list[dict]:
    rows = conn.execute(
        """SELECT r.rank, r.chunk_id, r.method, c.text, c.heading_path, c.line_start, c.line_end,
                  c.page_start, c.page_end, d.path AS doc, d.title, d.source_url, d.doc_code, c.index_config_id
           FROM retrievals r JOIN chunks c ON c.id = r.chunk_id JOIN documents d ON d.id = c.document_id
           WHERE r.query_id = ? ORDER BY r.rank""",
        (query_id,),
    ).fetchall()
    return [dict(r, marker=r["rank"], heading=r["heading_path"] or "") for r in rows]


def answer(conn: sqlite3.Connection, question: str, cfg: Config, source: str = "user",
           reuse_query_id: int | None = None) -> Result:
    t0 = time.perf_counter()
    route = classify(question)

    # 숫자형 + 장치 on이면 표 조회 도구(되묻기면 검색·생성 없이 바로 답한다)
    tool_results: list[dict] = []
    clarify: str | None = None
    if cfg.guards and route == "number":
        from app import tools
        tool_results, clarify = tools.lookup(question)

    retrieval = Retrieval(retriever=cfg.retriever)
    if clarify is None and reuse_query_id is None and cfg.retriever != "none":
        retrieval = search(question, cfg.depth, {"retriever": cfg.retriever, "method": cfg.method})

    with conn:  # 질문·검색·답·도구 기록을 한 트랜잭션으로 저장(생성 실패 시 반복 회차 복사본까지 롤백)
        query_id = conn.execute(
            "INSERT INTO queries(text, predicted_qtype, created_at, source) VALUES (?, ?, ?, ?)",
            (question, route, datetime.now().isoformat(timespec="seconds"), source),
        ).lastrowid
        if reuse_query_id is not None:
            conn.execute(
                """INSERT INTO retrievals(query_id, chunk_id, rank, score, dense_cos, method, vector_rank, sparse_rank)
                   SELECT ?, chunk_id, rank, score, dense_cos, method, vector_rank, sparse_rank
                   FROM retrievals WHERE query_id = ?""",
                (query_id, reuse_query_id),
            )
        else:
            store(conn, query_id, retrieval)
        hits = _hits(conn, query_id)
        passed = hits[: cfg.top_k]
        index_config_id = passed[0]["index_config_id"] if passed else None

        tool_sources = []
        for i, t in enumerate(tool_results, 1):
            t["marker"] = f"T{i}"
            doc = conn.execute("SELECT id, path, title, source_url FROM documents WHERE doc_code = ?",
                               (t["doc_code"],)).fetchone()
            conn.execute(
                "INSERT INTO tool_calls(query_id, tool_name, args_json, result_json, source_document_id) VALUES (?, ?, ?, ?, ?)",
                (query_id, t["tool"], json.dumps(t["args"], ensure_ascii=False),
                 json.dumps(t["rows"], ensure_ascii=False), doc["id"] if doc else None),
            )
            tool_sources.append({"kind": "tool", "marker": t["marker"], "doc": doc["path"] if doc else t["doc_code"],
                                 "title": t["title"], "url": doc["source_url"] if doc else None, "text": t["text"]})

        refused, reason, error_code, rank1_cos = False, None, None, None
        g = None
        if clarify is not None:
            text = clarify
        else:
            chunks = None if cfg.retriever == "none" else passed
            g = gen.generate(question, chunks, tool_results, timeout_s=cfg.timeout_s)
            text = g.text
            if g.error:
                refused, reason, error_code = True, "upstream_error", "UPSTREAM_ERROR"
            elif g.not_found:
                refused, reason = True, "not_found"
            if cfg.guards and not refused:
                from app import guard
                if hits:
                    rank1_cos = guard.rank1_cos(question, hits[0]["text"])
                    conn.execute("UPDATE retrievals SET dense_cos = ? WHERE query_id = ? AND rank = 1",
                                 (rank1_cos, query_id))
                if rank1_cos is not None and cfg.tau is not None and rank1_cos < cfg.tau:
                    refused, reason = True, "low_cos"
                elif not guard.citations_ok(text, passed, tool_results):
                    refused, reason = True, "bad_citation"
            elif cfg.guards and hits:
                # 거절된 답도 τ 재계산을 위해 1위 코사인은 남긴다
                from app import guard
                rank1_cos = guard.rank1_cos(question, hits[0]["text"])
                conn.execute("UPDATE retrievals SET dense_cos = ? WHERE query_id = ? AND rank = 1",
                             (rank1_cos, query_id))

        if not refused and clarify is None:
            for marker in sorted(m for m in gen_markers(text) if m <= len(passed)):
                conn.execute("UPDATE retrievals SET cited_marker = ? WHERE query_id = ? AND rank = ?",
                             (marker, query_id, marker))
        shown = text
        if refused:
            shown = f"{gen.REFUSAL_TEXT}\n{gen.REFUSAL_CONTACT}"
        latency_ms = (time.perf_counter() - t0) * 1000
        conn.execute(
            """INSERT INTO answers(query_id, index_config_id, text, refused, refuse_reason, input_tokens, output_tokens,
                                   latency_ms, retrieval_ms, model, prompt_version, error_code)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (query_id, index_config_id, text, int(refused), reason,
             g.input_tokens if g else 0, g.output_tokens if g else 0, latency_ms,
             None if reuse_query_id is not None else round(retrieval.retrieval_ms, 1),
             g.model if g else None, settings.prompt_version, error_code),
        )

    # 거절이면 인용 카드 대신 검색 근거만(UPSTREAM_ERROR) 또는 빈 목록
    chunk_sources = [] if (refused and error_code is None) else [
        {"kind": "chunk", "marker": h["marker"], "doc": h["doc"], "title": h["title"], "url": h["source_url"],
         "text": h["text"], "line_start": h["line_start"], "line_end": h["line_end"],
         "page_start": h["page_start"], "page_end": h["page_end"]}
        for h in passed
        if error_code or h["marker"] in gen_markers(text)
    ]
    return Result(
        query_id=query_id, route=route, answer=shown, refused=refused, refuse_reason=reason, error_code=error_code,
        sources=([] if refused else tool_sources) + chunk_sources,
        tokens={"input": g.input_tokens if g else 0, "output": g.output_tokens if g else 0},
        latency_ms=latency_ms, retrieval_ms=None if reuse_query_id is not None else retrieval.retrieval_ms,
        rank1_cos=rank1_cos,
    )


def gen_markers(text: str) -> set[int]:
    import re
    return {int(m) for m in re.findall(r"\[(\d{1,2})\]", text or "")}
