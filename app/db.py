"""SQLite 스키마(QWEN_02 §3, 13개 테이블). WAL 모드."""

import sqlite3
from pathlib import Path

from app.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    doc_code TEXT NOT NULL UNIQUE,          -- A06, G01 등 파일명 앞 3글자
    source_url TEXT NOT NULL UNIQUE,
    path TEXT NOT NULL,                     -- 파일 이름만(절대 경로 저장 금지)
    title TEXT NOT NULL,
    doc_type TEXT NOT NULL,                 -- md / hwp
    academic_year INTEGER,
    basis_year TEXT,
    viewed_on TEXT,
    collected_at TEXT,
    content_hash TEXT
);
CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(content_hash);

CREATE TABLE IF NOT EXISTS index_configs (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    chunk_size INTEGER NOT NULL,
    overlap INTEGER NOT NULL,
    embed_model TEXT NOT NULL,
    UNIQUE (chunk_size, overlap, embed_model)
);

CREATE TABLE IF NOT EXISTS index_runs (
    id INTEGER PRIMARY KEY,
    index_config_id INTEGER NOT NULL REFERENCES index_configs(id),
    started_at TEXT NOT NULL,
    finished_at TEXT,
    docs_total INTEGER,
    docs_changed INTEGER,
    seconds REAL,
    status TEXT NOT NULL CHECK (status IN ('running', 'ok', 'failed'))
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id),
    index_config_id INTEGER NOT NULL REFERENCES index_configs(id),
    ord INTEGER,                            -- 자체 청크 순서(Agent 청크는 NULL)
    ext_key TEXT,                           -- Agent 청크: MinSync doc_id:content_commit
    heading_path TEXT,
    academic_year INTEGER,
    text TEXT NOT NULL,
    token_count INTEGER,
    chunk_hash TEXT NOT NULL,
    line_start INTEGER,
    line_end INTEGER,
    page_start INTEGER,
    page_end INTEGER,
    embedding BLOB,
    UNIQUE (index_config_id, document_id, ord),
    UNIQUE (index_config_id, ext_key)
);

CREATE TABLE IF NOT EXISTS queries (
    id INTEGER PRIMARY KEY,
    text TEXT NOT NULL,
    predicted_qtype TEXT CHECK (predicted_qtype IN ('rule', 'number', 'schedule', 'out')),
    created_at TEXT NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('user', 'eval'))
);

CREATE TABLE IF NOT EXISTS retrievals (
    id INTEGER PRIMARY KEY,
    query_id INTEGER NOT NULL REFERENCES queries(id),
    chunk_id INTEGER NOT NULL REFERENCES chunks(id),
    rank INTEGER NOT NULL CHECK (rank BETWEEN 1 AND 10),
    score REAL,
    dense_cos REAL,
    method TEXT,                            -- 결과의 실제 mode 값
    vector_rank INTEGER,
    sparse_rank INTEGER,
    cited_marker INTEGER
);
CREATE INDEX IF NOT EXISTS idx_retrievals_query ON retrievals(query_id, rank);

CREATE TABLE IF NOT EXISTS answers (
    id INTEGER PRIMARY KEY,
    query_id INTEGER NOT NULL UNIQUE REFERENCES queries(id),
    index_config_id INTEGER REFERENCES index_configs(id),
    text TEXT,
    refused INTEGER NOT NULL DEFAULT 0,
    refuse_reason TEXT CHECK (refuse_reason IN
        ('low_cos', 'not_found', 'bad_citation', 'out_of_scope', 'upstream_error')),
    input_tokens INTEGER,
    output_tokens INTEGER,
    latency_ms REAL,
    retrieval_ms REAL,
    model TEXT,
    prompt_version TEXT,
    error_code TEXT
);

CREATE TABLE IF NOT EXISTS tool_calls (
    id INTEGER PRIMARY KEY,
    query_id INTEGER NOT NULL REFERENCES queries(id),
    tool_name TEXT NOT NULL,
    args_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    source_document_id INTEGER REFERENCES documents(id)
);

CREATE TABLE IF NOT EXISTS eval_questions (
    id INTEGER PRIMARY KEY,
    code TEXT NOT NULL UNIQUE,              -- R01 등
    text TEXT NOT NULL,
    qtype TEXT NOT NULL,                    -- 규정/숫자/일정/다단계/범위밖/충돌
    route_gold TEXT NOT NULL,               -- rule/number/schedule/out
    variant_group TEXT,
    expr_diff INTEGER NOT NULL,             -- 표현차 Y=1
    expected_refusal INTEGER NOT NULL,
    expected_value TEXT,
    gold_answer_points TEXT,
    need_all INTEGER NOT NULL DEFAULT 0,
    exclude_from_agg INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS eval_gold (
    id INTEGER PRIMARY KEY,
    eval_question_id INTEGER NOT NULL REFERENCES eval_questions(id),
    document_id INTEGER REFERENCES documents(id),
    gold_span TEXT NOT NULL,
    group_no INTEGER NOT NULL,              -- 원래 gold 행 번호. 같은 group의 허용 근거는 OR
    kind TEXT NOT NULL CHECK (kind IN ('original', 'g01'))
);
CREATE INDEX IF NOT EXISTS idx_eval_gold_question ON eval_gold(eval_question_id);

CREATE TABLE IF NOT EXISTS eval_runs (
    id INTEGER PRIMARY KEY,
    index_config_id INTEGER REFERENCES index_configs(id),
    retriever TEXT NOT NULL,
    label TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    config_json TEXT NOT NULL,
    rep INTEGER NOT NULL DEFAULT 1,
    base_run_id INTEGER REFERENCES eval_runs(id),
    peak_ram_mb REAL,
    note TEXT
);

CREATE TABLE IF NOT EXISTS eval_results (
    id INTEGER PRIMARY KEY,
    eval_run_id INTEGER NOT NULL REFERENCES eval_runs(id),
    eval_question_id INTEGER NOT NULL REFERENCES eval_questions(id),
    query_id INTEGER REFERENCES queries(id),
    gold_rank INTEGER,
    route_ok INTEGER,
    cite_valid REAL,
    cite_grounded REAL,
    refusal_ok INTEGER,
    value_ok INTEGER,
    hallucinated INTEGER,
    correct_ungrounded INTEGER,
    actual_method TEXT
);
CREATE INDEX IF NOT EXISTS idx_eval_results_run ON eval_results(eval_run_id);

CREATE TABLE IF NOT EXISTS decompositions (
    id INTEGER PRIMARY KEY,
    query_id INTEGER NOT NULL UNIQUE REFERENCES queries(id),
    sub_questions_json TEXT NOT NULL,       -- 하위 질문 목록
    calls_json TEXT NOT NULL,               -- 하위 질문별 Agent 호출(검색기, 지연 ms, 결과 수)
    input_tokens INTEGER,
    output_tokens INTEGER
);

CREATE TABLE IF NOT EXISTS answer_cache (
    key TEXT PRIMARY KEY,
    answer_id INTEGER NOT NULL REFERENCES answers(id),
    created_at TEXT NOT NULL
);
"""


def connect(path: Path | None = None, shared: bool = False) -> sqlite3.Connection:
    """shared=True면 여러 스레드(FastAPI 요청)에서 쓴다. 호출 쪽이 잠금으로 순서를 지킨다."""
    path = path or settings.db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30, check_same_thread=not shared)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    return conn
