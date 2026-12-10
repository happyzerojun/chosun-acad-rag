"""문서 읽기·정제·청킹.

DOCS_DIR의 md를 읽어 documents·chunks에 넣는다. hwp·pdf는 자체 적재하지 않는다
(첨부는 Agent 색인에만 있다). 수강가이드 hwp(G01)는 documents 행만 미리 둔다.
파일 해시가 같고 청크가 있으면 건너뛰고, 바뀐 문서는 해시 갱신과 청크 교체를 한 트랜잭션으로 한다.
"""

import hashlib
import re
import sqlite3
import statistics
from datetime import datetime
from functools import lru_cache

from tokenizers import Tokenizer
from huggingface_hub import try_to_load_from_cache

from app.config import settings
from app.db import connect

G01 = {
    "doc_code": "G01",
    "title": "2026-2 수강가이드(hwp)",
    # 같은 페이지(A03 종합안내)의 첨부라 source_url UNIQUE를 지키려고 파일명을 # 뒤에 붙인다
    "source_url": "https://acguide.chosun.ac.kr/acguide/9252/subview.do#G01_2026-2_course_guide.hwp",
    "path": "G01_2026-2_course_guide.hwp",
    "doc_type": "hwp",
    "academic_year": 2026,
    "basis_year": "2026-2",
}
# 졸업 문서(acguide 9273): 이 제목 이후 표 부분은 9247 표와 중복된 옛 판이라 청킹하지 않는다
GRAD_DOC_URL = "acguide/9273/"
GRAD_TABLE_HEADING = "입학년도별 졸업이수 학점"


@lru_cache(maxsize=1)
def tokenizer() -> Tokenizer:
    path = try_to_load_from_cache("BAAI/bge-m3", "tokenizer.json")
    if not isinstance(path, str):
        raise RuntimeError("bge-m3 tokenizer.json이 HF 캐시에 없다")
    return Tokenizer.from_file(path)


def count_tokens(text: str) -> int:
    return len(tokenizer().encode(text, add_special_tokens=False).ids)


def index_config_id(conn: sqlite3.Connection) -> int:
    chunk_size = settings.chunk_size
    overlap = chunk_size // 10
    name = f"self:chunk{chunk_size}:overlap{overlap}"
    conn.execute(
        "INSERT OR IGNORE INTO index_configs(name, chunk_size, overlap, embed_model) VALUES (?, ?, ?, 'none')",
        (name, chunk_size, overlap),
    )
    return conn.execute("SELECT id FROM index_configs WHERE name = ?", (name,)).fetchone()[0]


def parse(raw: str) -> tuple[dict, str]:
    meta: dict[str, str] = {}
    body = raw
    if raw.startswith("---\n"):
        head, _, body = raw[4:].partition("\n---\n")
        for line in head.splitlines():
            key, sep, value = line.partition(":")
            if sep:
                meta[key.strip()] = value.strip()
    return meta, body


def academic_year(basis_year: str) -> int | None:
    # "2026", "2026-2", "2026 동계…", "2026학년도 2학기"만 한 해로 본다. 범위·표기 없음은 NULL(모든 연도)
    m = re.match(r"^(\d{4})(?:$|-\d|학년도| 동계)", basis_year or "")
    return int(m.group(1)) if m else None


def clean(meta: dict, body: str) -> list[str]:
    lines = [line.rstrip() for line in body.splitlines()]
    if GRAD_DOC_URL in meta.get("source_url", ""):
        for i, line in enumerate(lines):
            if line.strip() == GRAD_TABLE_HEADING:
                lines = lines[:i]
                break
    # 저장 때 붙인 메모 줄은 원문이 아니다
    return [line for line in lines if not line.lstrip().startswith("(저장 메모")]


def is_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 40 or "|" in s:
        return False
    if s[0] in "-※*▶■◦•·(<[" or re.match(r"^\d+[.)]", s):
        return False
    return not re.search(r"(다|요|음|함|됨|임)[.)]?$|[.:：,]$", s)


def sections(lines: list[str]) -> list[tuple[str, list[str]]]:
    out: list[tuple[str, list[str]]] = []
    heading, buf = "", []
    for line in lines:
        if is_heading(line):
            if any(x.strip() for x in buf):
                out.append((heading, buf))
                buf = []
            heading = line.strip()
        buf.append(line)
    if any(x.strip() for x in buf):
        out.append((heading, buf))
    return out


def split_long(lines: list[str], limit: int, overlap: int) -> list[list[str]]:
    """한 제목 아래가 limit을 넘으면 줄 단위로 자르고 앞 조각 끝 overlap 토큰만큼 겹친다."""
    parts, cur, cur_tokens = [], [], 0
    for line in lines:
        t = count_tokens(line) + 1
        if cur and cur_tokens + t > limit:
            parts.append(cur)
            tail, tail_tokens = [], 0
            for prev in reversed(cur):
                tail_tokens += count_tokens(prev) + 1
                if tail_tokens > overlap:
                    break
                tail.insert(0, prev)
            cur, cur_tokens = tail, sum(count_tokens(x) + 1 for x in tail)
        cur.append(line)
        cur_tokens += t
    if cur:
        parts.append(cur)
    return parts


def chunk(title: str, lines: list[str]) -> list[tuple[str, str]]:
    """제목 단위로 묶어 CHUNK_SIZE 토큰 이하 청크를 만든다. (heading_path, text) 목록."""
    limit, overlap = settings.chunk_size, settings.chunk_size // 10
    out: list[tuple[str, str]] = []
    cur_heads: list[str] = []
    cur_lines: list[str] = []
    cur_tokens = 0

    def flush():
        nonlocal cur_heads, cur_lines, cur_tokens
        text = "\n".join(x for x in cur_lines if x.strip())
        if text:
            path = " > ".join([title] + [h for h in cur_heads if h][:3])
            out.append((path, text))
        cur_heads, cur_lines, cur_tokens = [], [], 0

    for heading, sec in sections(lines):
        tokens = count_tokens("\n".join(sec))
        if tokens > limit:
            flush()
            for part in split_long(sec, limit, overlap):
                cur_heads, cur_lines = [heading], part
                flush()
            continue
        if cur_lines and cur_tokens + tokens > limit:
            flush()
        cur_heads.append(heading)
        cur_lines.extend(sec)
        cur_tokens += tokens
    flush()
    return out


def upsert_document(conn: sqlite3.Connection, doc: dict) -> int:
    conn.execute(
        """INSERT INTO documents(doc_code, source_url, path, title, doc_type, academic_year,
                                 basis_year, viewed_on, collected_at, content_hash)
           VALUES (:doc_code, :source_url, :path, :title, :doc_type, :academic_year,
                   :basis_year, :viewed_on, :collected_at, :content_hash)
           ON CONFLICT(doc_code) DO UPDATE SET
               source_url = excluded.source_url, path = excluded.path, title = excluded.title,
               doc_type = excluded.doc_type, academic_year = excluded.academic_year,
               basis_year = excluded.basis_year, viewed_on = excluded.viewed_on""",
        {"viewed_on": None, "collected_at": None, "content_hash": None, **doc},
    )
    return conn.execute("SELECT id FROM documents WHERE doc_code = ?", (doc["doc_code"],)).fetchone()[0]


def ingest() -> dict:
    conn = connect()
    with conn:
        cfg = index_config_id(conn)
        upsert_document(conn, G01)
    files = sorted(p for p in settings.docs_dir.glob("*.md") if re.match(r"^[ABD]\d\d_", p.name))
    changed = skipped = 0
    for path in files:
        raw = path.read_bytes()
        content_hash = hashlib.sha256(raw).hexdigest()
        meta, body = parse(raw.decode("utf-8"))
        code = meta.get("doc_id") or path.name[:3]
        row = conn.execute(
            """SELECT d.id, d.content_hash,
                      (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id AND c.index_config_id = ?) AS n
               FROM documents d WHERE d.doc_code = ?""",
            (cfg, code),
        ).fetchone()
        if row and row["content_hash"] == content_hash and row["n"] > 0:
            skipped += 1
            continue
        year = academic_year(meta.get("basis_year", ""))
        pieces = chunk(meta.get("title", path.stem), clean(meta, body))
        # 해시 갱신과 청크 교체는 같은 트랜잭션
        with conn:
            doc_id = upsert_document(conn, {
                "doc_code": code,
                "source_url": meta["source_url"],
                "path": path.name,
                "title": meta.get("title", path.stem),
                "doc_type": "md",
                "academic_year": year,
                "basis_year": meta.get("basis_year"),
                "viewed_on": meta.get("viewed_on"),
                "collected_at": datetime.now().isoformat(timespec="seconds"),
            })
            conn.execute("DELETE FROM chunks WHERE document_id = ? AND index_config_id = ?", (doc_id, cfg))
            conn.executemany(
                """INSERT INTO chunks(document_id, index_config_id, ord, heading_path, academic_year,
                                      text, token_count, chunk_hash)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (doc_id, cfg, i, heading, year, text, count_tokens(text),
                     hashlib.sha256(text.encode()).hexdigest())
                    for i, (heading, text) in enumerate(pieces)
                ],
            )
            conn.execute("UPDATE documents SET content_hash = ? WHERE id = ?", (content_hash, doc_id))
        changed += 1
    docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    tokens = [r[0] for r in conn.execute("SELECT token_count FROM chunks WHERE index_config_id = ?", (cfg,))]
    conn.close()
    return {
        "files": len(files),
        "changed": changed,
        "skipped": skipped,
        "documents": docs,
        "chunks": len(tokens),
        "avg_tokens": round(statistics.mean(tokens), 1) if tokens else 0,
        "max_tokens": max(tokens, default=0),
    }


if __name__ == "__main__":
    stats = ingest()
    print(" ".join(f"{k}={v}" for k, v in stats.items()))
