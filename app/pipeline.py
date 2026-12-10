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
from app.retrieve import Retrieval, insert_retrievals, retrieval_rows, search, upsert_chunks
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
    decompose: bool = False      # 다단계 질문 분해(서비스 /ask는 켬, 러너는 --decompose on일 때만)
    decompose_top_k: int = 8

    def as_dict(self) -> dict:
        return {"retriever": self.retriever, "method": self.method, "guards": "on" if self.guards else "off",
                "top_k": self.top_k, "tau": self.tau, "depth": self.depth,
                "decompose": "on" if self.decompose else "off"}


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


def _hits(conn: sqlite3.Connection, rows: list[dict]) -> list[dict]:
    """retrievals 행(chunk_id·rank·method)에 청크·문서 정보를 붙인다."""
    out = []
    for r in sorted(rows, key=lambda x: x["rank"]):
        c = conn.execute(
            """SELECT c.text, c.heading_path, c.line_start, c.line_end, c.page_start, c.page_end, c.index_config_id,
                      d.path AS doc, d.title, d.source_url, d.doc_code
               FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id = ?""", (r["chunk_id"],)).fetchone()
        out.append({**dict(c), **r, "marker": r["rank"], "heading": c["heading_path"] or ""})
    return out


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
    elif cfg.guards and route != "out":
        # 다단계형: 규정 질문이라도 입학년도·학과가 있으면 졸업학점 표 행을 보조 근거로 함께 넘긴다
        from app import tools
        tool_results = tools.supporting(question)

    retrieval = Retrieval(retriever=cfg.retriever)
    decomp: dict | None = None
    if reuse_query_id is not None:
        rows = [dict(r) for r in conn.execute(
            """SELECT chunk_id, rank, score, dense_cos, method, vector_rank, sparse_rank
               FROM retrievals WHERE query_id = ?""", (reuse_query_id,))]
    elif clarify is None and cfg.retriever != "none":
        # 다단계형(규정형인데 입학년도·학과가 있어 표 행과 다른 규정을 이어야 하는 질문)이면 하위 질문으로 나눠 따로 검색한다
        subs: list[str] = []
        if cfg.decompose and cfg.guards and route == "rule" and tool_results:
            subs, d_in, d_out = gen.decompose(question, timeout_s=cfg.timeout_s)
        if subs:
            parts = [search(sq, cfg.depth, {"retriever": cfg.retriever, "method": cfg.method}) for sq in subs]
            with conn:
                for part in parts:
                    upsert_chunks(conn, part)
            merged, seen = [], set()
            for i in range(cfg.depth):  # 하위 질문 결과를 번갈아 합치고 같은 청크는 한 번만
                for part in parts:
                    if i < len(part.hits) and part.hits[i].chunk_id not in seen:
                        seen.add(part.hits[i].chunk_id)
                        merged.append(part.hits[i])
            merged = merged[: cfg.depth]
            for rank, h in enumerate(merged, 1):
                h.rank = rank
            retrieval = Retrieval(merged, sum(p_.retrieval_ms for p_ in parts), cfg.retriever, parts[0].method)
            decomp = {"subs": subs, "in": d_in, "out": d_out,
                      "calls": [{"question": sq, "retriever": cfg.retriever, "ms": round(p_.retrieval_ms, 1),
                                 "hits": len(p_.hits)} for sq, p_ in zip(subs, parts)]}
        else:
            retrieval = search(question, cfg.depth, {"retriever": cfg.retriever, "method": cfg.method})
            with conn:  # Agent 청크는 질문과 무관한 색인 내용이라 먼저 upsert해 둔다
                upsert_chunks(conn, retrieval)
        rows = retrieval_rows(retrieval)
    else:
        rows = []
    hits = _hits(conn, rows)
    passed = hits[: (cfg.decompose_top_k if decomp else cfg.top_k)]
    index_config_id = passed[0]["index_config_id"] if passed else None
    for i, t in enumerate(tool_results, 1):
        t["marker"] = f"T{i}"

    # 생성과 판정은 트랜잭션 밖에서 한다(생성 2~5초 동안 쓰기 잠금을 잡지 않게)
    refused, reason, error_code, rank1_cos = False, None, None, None
    g = None
    if clarify is not None:
        text = clarify
    else:
        g = gen.generate(question, None if cfg.retriever == "none" else passed, tool_results, timeout_s=cfg.timeout_s)
        text = g.text
        if g.error:
            refused, reason, error_code = True, "upstream_error", "UPSTREAM_ERROR"
        elif g.not_found:
            refused, reason = True, "not_found"
        if cfg.guards and hits:
            from app import guard
            # 거절된 답도 τ 재계산을 위해 1위 코사인을 남긴다
            rank1_cos = hits[0]["dense_cos"] if hits[0].get("dense_cos") is not None else guard.rank1_cos(question, hits[0]["text"])
            hits[0]["dense_cos"] = rank1_cos
            rows = [{**r, "dense_cos": rank1_cos if r["rank"] == 1 else r["dense_cos"]} for r in rows]
        if cfg.guards and not refused:
            from app import guard
            if rank1_cos is not None and cfg.tau is not None and rank1_cos < cfg.tau:
                refused, reason = True, "low_cos"
            elif not guard.citations_ok(text, passed, tool_results, question):
                refused, reason = True, "bad_citation"
    cited = set() if refused or clarify is not None else {m for m in gen_markers(text) if m <= len(passed)}
    rows = [{**r, "cited_marker": r["rank"] if r["rank"] in cited else None} for r in rows]
    shown = f"{gen.REFUSAL_TEXT}\n{gen.REFUSAL_CONTACT}" if refused else text

    tool_sources = []
    with conn:  # 질문·검색 기록(반복 회차는 복사본)·도구 호출·답을 한 트랜잭션으로 저장
        query_id = conn.execute(
            "INSERT INTO queries(text, predicted_qtype, created_at, source) VALUES (?, ?, ?, ?)",
            (question, route, datetime.now().isoformat(timespec="seconds"), source),
        ).lastrowid
        insert_retrievals(conn, query_id, [{k: r[k] for k in ("chunk_id", "rank", "score", "dense_cos", "method",
                                                                "vector_rank", "sparse_rank")} for r in rows])
        for r in rows:
            if r["cited_marker"]:
                conn.execute("UPDATE retrievals SET cited_marker = ? WHERE query_id = ? AND rank = ?",
                             (r["cited_marker"], query_id, r["rank"]))
        for t in tool_results:
            doc = conn.execute("SELECT id, path, title, source_url FROM documents WHERE doc_code = ?",
                               (t["doc_code"],)).fetchone()
            conn.execute(
                "INSERT INTO tool_calls(query_id, tool_name, args_json, result_json, source_document_id) VALUES (?, ?, ?, ?, ?)",
                (query_id, t["tool"], json.dumps(t["args"], ensure_ascii=False),
                 json.dumps(t["rows"], ensure_ascii=False), doc["id"] if doc else None),
            )
            tool_sources.append({"kind": "tool", "marker": t["marker"], "doc": doc["path"] if doc else t["doc_code"],
                                 "title": t["title"], "url": doc["source_url"] if doc else None, "text": t["text"]})
        if decomp:
            conn.execute(
                "INSERT INTO decompositions(query_id, sub_questions_json, calls_json, input_tokens, output_tokens) VALUES (?, ?, ?, ?, ?)",
                (query_id, json.dumps(decomp["subs"], ensure_ascii=False), json.dumps(decomp["calls"], ensure_ascii=False),
                 decomp["in"], decomp["out"]))
        latency_ms = (time.perf_counter() - t0) * 1000
        conn.execute(
            """INSERT INTO answers(query_id, index_config_id, text, refused, refuse_reason, input_tokens, output_tokens,
                                   latency_ms, retrieval_ms, model, prompt_version, error_code)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (query_id, index_config_id, text, int(refused), reason,
             (g.input_tokens or 0 if g else 0) + (decomp["in"] if decomp else 0),
             (g.output_tokens or 0 if g else 0) + (decomp["out"] if decomp else 0), latency_ms,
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
