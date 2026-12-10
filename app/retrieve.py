"""검색, RRF.

Retriever 포트 search(question, k, config) 뒤에 구현을 둔다.
- none: 검색 없음(① Qwen 단독)
- agent: 미리 만든 Agent 색인(~/work/idx_eval)을 Agent 안의 MinSync CLI로 `query --mode <METHOD>` 호출(측정용)
- agent_cli: Agent `autorag lite retrieve`(서비스 /ask 기본 검색)
색인 폴더는 읽기만 한다. refresh·reset을 하지 않는다.
"""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.config import settings
from app.db import connect

AGENT_CONFIGS = {
    # name: (chunk_size, overlap, embed_model) — index_configs UNIQUE 조합이 겹치지 않게 embed_model에 이름을 둔다
    "agent": ("agent:idx_eval:minsync-line-cdc", 4096, 0),
    "agent_cli": ("agent:idx_eval:lite-retrieve", 4096, 0),
}
TIMEOUT_S = 30


@dataclass
class Hit:
    file_name: str            # corpus 파일명(절대 경로 아님)
    text: str
    score: float | None
    rank: int
    mode: str
    ext_key: str
    heading: str = ""
    vector_rank: int | None = None
    sparse_rank: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    page_start: int | None = None
    page_end: int | None = None
    chunk_id: int | None = None
    doc_code: str = ""

    def __post_init__(self):
        self.doc_code = self.file_name[:3]


@dataclass
class Retrieval:
    hits: list[Hit] = field(default_factory=list)
    retrieval_ms: float = 0.0
    retriever: str = "none"
    method: str | None = None
    year: int | None = None


def question_year(question: str) -> int | None:
    """학사 연도만 본다. '2024학년도 입학'·'24학번' 같은 입학년도는 문서 연도 필터에 쓰지 않는다."""
    m = re.search(r"(20\d\d)\s*학년도(?!\s*(?:이후\s*)?입학)", question) or re.search(
        r"(20\d\d)\s*[-.]\s*[12]\s*학기", question
    )
    return int(m.group(1)) if m else None


def _strip_md(path: str) -> str:
    name = Path(path).name
    return name[:-3] if name.endswith(".md") else name


def minsync(question: str, method: str, k: int) -> list[Hit]:
    cmd = [str(settings.minsync_bin), "query", "--mode", method, "-k", str(k), "--format", "json", question]
    env = dict(os.environ)
    if settings.qwen_api_key and not env.get("OPENAI_API_KEY"):
        # API 임베더(openai:…) 색인(⑤ idx_qwen)용. 이 하위 프로세스에만 넘긴다
        env["OPENAI_API_KEY"] = settings.qwen_api_key
    out = subprocess.run(cmd, cwd=settings.minsync_dir, env=env, capture_output=True, text=True, timeout=TIMEOUT_S)
    if out.returncode != 0:
        raise RuntimeError(f"minsync 실패(exit {out.returncode}): {out.stderr.strip()[:300]}")
    hits = []
    for row in json.loads(out.stdout or "[]"):
        text = row.get("text", "")
        # 첫 줄에 path가 한 번 더 붙어 있다
        if text.startswith(row.get("path", "\0")):
            text = text.split("\n", 1)[1] if "\n" in text else ""
        hits.append(Hit(
            file_name=_strip_md(row["path"]),
            text=text,
            score=row.get("score"),
            rank=row.get("rank", len(hits) + 1),
            mode=row.get("mode", method),
            ext_key=f"{row['doc_id']}:{row.get('content_commit', '')}",
            heading=row.get("heading_path", ""),
            vector_rank=row.get("vector_rank"),
            sparse_rank=row.get("sparse_rank"),
        ))
    return hits


def lite_retrieve(question: str, k: int) -> list[Hit]:
    env = {
        **os.environ,
        "AUTORAG_HOME": str(settings.agent_home),
        "AUTORAG_CONFIG": str(settings.agent_home / "config.json"),
        "AUTORAG_NO_UPDATE_CHECK": "1",
    }
    cmd = ["autorag", "lite", "retrieve", "--json", "--top-k", str(k), question]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=TIMEOUT_S)
    if out.returncode != 0:
        raise RuntimeError(f"autorag lite retrieve 실패(exit {out.returncode}): {out.stderr.strip()[:300]}")
    hits = []
    for row in json.loads(out.stdout).get("results", []):
        meta = row.get("metadata", {})
        content = row.get("content") or row.get("text") or ""
        first, _, rest = content.partition("\n")
        heading = meta.get("section") or ""
        text = rest if first.startswith("files/") else content
        hits.append(Hit(
            # source에 절대 경로가 찍히므로 파일명만 남긴다(제출 전 차단 ③)
            file_name=Path(row.get("source", "")).name,
            text=text,
            score=row.get("score"),
            rank=row.get("number", len(hits) + 1),
            mode=row.get("method") or meta.get("method", "lite"),
            ext_key=meta.get("minsyncChunkId") or hashlib.sha256(content.encode()).hexdigest(),
            heading=heading,
            line_start=meta.get("lineNumber"),
            line_end=meta.get("lineEnd"),
            page_start=meta.get("pageStart"),
            page_end=meta.get("pageEnd"),
        ))
    return hits


def search(question: str, k: int = 10, config: dict | None = None) -> Retrieval:
    """Retriever 포트. config: retriever(none/agent/agent_cli), method(sparse/hybrid/bm25/vector)."""
    config = config or {}
    retriever = config.get("retriever", settings.retriever)
    method = config.get("method", settings.method)
    year = question_year(question)
    if retriever == "none":
        return Retrieval(retriever="none")
    t0 = time.perf_counter()
    want = k * 2 if year else k
    if retriever == "agent":
        hits = minsync(question, method, want)
    elif retriever == "agent_cli":
        hits = lite_retrieve(question, want)
        method = "lite"
    else:
        raise ValueError(f"알 수 없는 retriever: {retriever}")
    if year:
        years = _doc_years()
        hits = [h for h in hits if years.get(h.doc_code) in (None, year)]
    hits = hits[:k]
    for i, h in enumerate(hits, 1):
        h.rank = i
    return Retrieval(hits, (time.perf_counter() - t0) * 1000, retriever, method, year)


_YEARS: dict[str, int | None] | None = None


def _doc_years() -> dict[str, int | None]:
    global _YEARS
    if _YEARS is None:
        conn = connect()
        _YEARS = {r["doc_code"]: r["academic_year"] for r in conn.execute("SELECT doc_code, academic_year FROM documents")}
        conn.close()
    return _YEARS


def agent_config_id(conn: sqlite3.Connection, retriever: str) -> int:
    name, size, overlap = AGENT_CONFIGS[retriever]
    # 다른 Agent 색인(예: ⑤ ~/work/idx_qwen)이면 이름을 바꿔 청크를 따로 둔다
    index = next((part for part in settings.minsync_dir.parts if part.startswith("idx_")), "idx_eval")
    name = name.replace("idx_eval", index)
    conn.execute(
        "INSERT OR IGNORE INTO index_configs(name, chunk_size, overlap, embed_model) VALUES (?, ?, ?, ?)",
        (name, size, overlap, name),
    )
    return conn.execute("SELECT id FROM index_configs WHERE name = ?", (name,)).fetchone()[0]


def upsert_chunks(conn: sqlite3.Connection, result: Retrieval) -> None:
    """Agent 결과 청크를 agent 전용 index_config 아래 chunks에 upsert하고 hit.chunk_id를 채운다."""
    if result.retriever == "none" or not result.hits:
        return
    cfg = agent_config_id(conn, result.retriever)
    doc_ids = {r["doc_code"]: r["id"] for r in conn.execute("SELECT id, doc_code FROM documents")}
    for h in result.hits:
        doc_id = doc_ids.get(h.doc_code)
        if doc_id is None:
            raise RuntimeError(f"documents에 없는 문서: {h.file_name}")
        conn.execute(
            """INSERT INTO chunks(document_id, index_config_id, ext_key, heading_path, academic_year, text,
                                  chunk_hash, line_start, line_end, page_start, page_end)
               VALUES (?, ?, ?, ?, (SELECT academic_year FROM documents WHERE id = ?), ?, ?, ?, ?, ?, ?)
               ON CONFLICT(index_config_id, ext_key) DO UPDATE SET text = excluded.text,
                   heading_path = excluded.heading_path, chunk_hash = excluded.chunk_hash""",
            (doc_id, cfg, h.ext_key, h.heading, doc_id, h.text, hashlib.sha256(h.text.encode()).hexdigest(),
             h.line_start, h.line_end, h.page_start, h.page_end),
        )
        h.chunk_id = conn.execute(
            "SELECT id FROM chunks WHERE index_config_id = ? AND ext_key = ?", (cfg, h.ext_key)
        ).fetchone()[0]


def retrieval_rows(result: Retrieval) -> list[dict]:
    return [{"chunk_id": h.chunk_id, "rank": h.rank, "score": h.score, "dense_cos": None, "method": h.mode,
             "vector_rank": h.vector_rank, "sparse_rank": h.sparse_rank} for h in result.hits]


def insert_retrievals(conn: sqlite3.Connection, query_id: int, rows: list[dict]) -> None:
    conn.executemany(
        """INSERT INTO retrievals(query_id, chunk_id, rank, score, dense_cos, method, vector_rank, sparse_rank)
           VALUES (:query_id, :chunk_id, :rank, :score, :dense_cos, :method, :vector_rank, :sparse_rank)""",
        [{**r, "query_id": query_id} for r in rows],
    )


def store(conn: sqlite3.Connection, query_id: int, result: Retrieval) -> None:
    """청크 upsert + retrievals 저장(순위·점수·실제 방식)."""
    upsert_chunks(conn, result)
    insert_retrievals(conn, query_id, retrieval_rows(result))


def main() -> None:
    p = argparse.ArgumentParser(description="상위 10개 검색 결과 출력")
    p.add_argument("question")
    p.add_argument("--retriever", default="agent", choices=["agent", "agent_cli"])
    p.add_argument("--method", default="sparse", choices=["sparse", "hybrid", "bm25", "vector"])
    p.add_argument("-k", type=int, default=settings.retrieve_depth)
    a = p.parse_args()
    r = search(a.question, a.k, {"retriever": a.retriever, "method": a.method})
    print(f"retriever={r.retriever} method={r.method} year_filter={r.year} hits={len(r.hits)} ms={r.retrieval_ms:.0f}")
    for h in r.hits:
        extra = f" lines={h.line_start}-{h.line_end} pages={h.page_start}-{h.page_end}" if h.line_start else ""
        ranks = f" vector_rank={h.vector_rank} sparse_rank={h.sparse_rank}" if a.retriever == "agent" else ""
        score = f"{h.score:.3f}" if isinstance(h.score, (int, float)) else h.score
        print(f"{h.rank:2d} {h.file_name} score={score} mode={h.mode}{ranks}{extra}")


if __name__ == "__main__":
    main()
