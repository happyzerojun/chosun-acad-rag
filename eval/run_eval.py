"""채점·표 생성(결과는 eval/results/).

질문 마크다운(eval/eval_questions.md v2, 34문항)을 eval_questions·eval_gold에 적재하고,
설정(retriever, method, guards, chunk_size, top_k, tau)별로 전체 질문을 캐시 끈 상태로 실행해 채점한다.
지표 정의는 QWEN_03 §2. 적중 판정은 eval_questions.md §2-1(원래 gold 또는 G01 허용 문장).

  uv run python -m eval.run_eval --retriever agent --method sparse --guards off --top-k 5 --chunk-size 512
"""

import argparse
import json
import platform
import re
import statistics
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import psutil

from app import generate as gen
from app.config import ROOT, settings
from app.db import connect
from app.pipeline import Config, answer, gen_markers

QUESTIONS_MD = ROOT / "eval" / "eval_questions.md"
RESULTS_DIR = ROOT / "eval" / "results"
ROUTE = {"규정": "rule", "숫자": "number", "일정": "schedule", "범위밖": "out"}
TYPES = ["규정", "숫자", "일정", "다단계", "범위밖", "충돌"]
HIT_TYPES = {"규정", "일정", "다단계", "충돌"}


# ---------- 적재 ----------

def _cells(line: str) -> list[str]:
    # 표 칸 구분은 이스케이프되지 않은 | 만. 셀 안의 \| 는 원문 표 칸 구분이라 | 로 되돌린다
    parts = re.split(r"(?<!\\)\|", line.strip())[1:-1]
    return [p.strip().replace("\\|", "|") for p in parts]


def _section(md: str, title: str) -> list[list[str]]:
    start = md.index(title)
    nxt = md.find("\n## ", start + len(title))
    body = md[start: nxt if nxt != -1 else None]
    rows = [_cells(l) for l in body.splitlines() if l.startswith("| ") and not l.startswith("|---")]
    return rows[1:]  # 머리글 제외


def load_questions(conn) -> tuple[int, int]:
    md = QUESTIONS_MD.read_text(encoding="utf-8")
    doc_ids = {r["doc_code"]: r["id"] for r in conn.execute("SELECT id, doc_code FROM documents")}
    with conn:
        conn.execute("DELETE FROM eval_gold")
        for c in _section(md, "## 1. eval_questions"):
            code, qtype, route, text, vg, diff, refusal, value, points = c[:9]
            conn.execute(
                """INSERT INTO eval_questions(code, text, qtype, route_gold, variant_group, expr_diff, expected_refusal,
                                              expected_value, gold_answer_points, need_all, exclude_from_agg)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(code) DO UPDATE SET text = excluded.text, qtype = excluded.qtype,
                       route_gold = excluded.route_gold, variant_group = excluded.variant_group,
                       expr_diff = excluded.expr_diff, expected_refusal = excluded.expected_refusal,
                       expected_value = excluded.expected_value, gold_answer_points = excluded.gold_answer_points,
                       need_all = excluded.need_all, exclude_from_agg = excluded.exclude_from_agg""",
                (code, text, qtype, ROUTE[route], vg or None, int(diff == "Y"), int(refusal == "true"),
                 value or None, points or None, int(qtype in ("다단계", "충돌")),
                 int(code == "C03")),  # C03은 정답 날짜 확정 대기라 집계 제외
            )
        qids = {r["code"]: r["id"] for r in conn.execute("SELECT id, code FROM eval_questions")}
        groups: dict[str, list[str]] = {}  # code -> 원래 gold 행의 문서 코드(group_no 순서)
        for c in _section(md, "## 2. eval_gold"):
            code, doc, _url, span = c[:4]
            doc_code = re.match(r"[ABD]\d\d", doc).group(0)
            groups.setdefault(code, []).append(doc_code)
            conn.execute(
                "INSERT INTO eval_gold(eval_question_id, document_id, gold_span, group_no, kind) VALUES (?, ?, ?, ?, 'original')",
                (qids[code], doc_ids.get(doc_code), span, len(groups[code])),
            )
        for c in _section(md, "## 2-1. G01"):
            codes = re.findall(r"[RNSMOC]\d\d", c[0])
            docs = set(re.findall(r"[ABD]\d\d", c[1]))
            span = c[3]
            for code in codes:
                for group_no, doc_code in enumerate(groups.get(code, []), 1):
                    if doc_code in docs:
                        conn.execute(
                            "INSERT INTO eval_gold(eval_question_id, document_id, gold_span, group_no, kind) VALUES (?, ?, ?, ?, 'g01')",
                            (qids[code], doc_ids["G01"], span, group_no),
                        )
    n_q = conn.execute("SELECT COUNT(*) FROM eval_questions").fetchone()[0]
    n_g = conn.execute("SELECT COUNT(*) FROM eval_gold").fetchone()[0]
    return n_q, n_g


# ---------- 적중 판정 ----------

def norm(s: str) -> str:
    s = s.replace("\\~", "~").replace("∼", "~").replace("\\", "")
    return re.sub(r"\s+", "", s)


def span_matches(span: str, chunk_text: str) -> bool:
    chunk = norm(chunk_text)
    span = re.sub(r"\s*\(\d+줄.*$", "", span)          # G01 표의 줄 번호 메모
    span = span.replace("…", "").replace("(…)", "")
    if span.startswith("(") and "표)" in span.split(")")[0] + ")":
        # 표 행: 학과명+숫자 포함 여부로 본다(§3 채점 메모)
        body = span[span.index(")") + 1:]
        tokens = [t for t in re.split(r"[\s,]+", body) if t]
        return all(norm(t) in chunk for t in tokens)
    return all(norm(part) in chunk for part in span.split(" / ") if part.strip())


def gold_rank(gold: dict[int, list[str]], hits: list[dict], need_all: bool) -> int | None:
    if not gold:
        return None
    first = {}
    for g, spans in gold.items():
        for h in hits:
            if any(span_matches(s, h["text"]) for s in spans):
                first[g] = h["rank"]
                break
    if need_all:
        return max(first.values()) if len(first) == len(gold) else None
    return min(first.values()) if first else None


def value_patterns(expected: str) -> list[re.Pattern]:
    pats = []
    for y, m, d in re.findall(r"(\d{4})-(\d{2})-(\d{2})", expected):
        pats.append(re.compile(rf"(?<!\d){int(m)}\s*(?:\.|월)\s*0?{int(d)}(?!\d)"))
    for h, mi in re.findall(r"(\d{2}):(\d{2})", expected):
        pats.append(re.compile(rf"{int(h)}:{mi}|{int(h)}시"))
    if not pats:
        pats.append(re.compile(rf"(?<!\d){re.escape(expected.strip())}(?!\d)"))
    return pats


def value_in(expected: str, text: str) -> bool:
    return all(p.search(text or "") for p in value_patterns(expected))


# ---------- 실행 ----------

class RamSampler:
    """이 프로세스와 자식(minsync·node) RSS 합의 최대값(MB)."""

    def __init__(self):
        self.peak = 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        me = psutil.Process()
        while not self._stop.is_set():
            total = 0
            for p in [me, *me.children(recursive=True)]:
                try:
                    total += p.memory_info().rss
                except psutil.Error:
                    pass
            self.peak = max(self.peak, total / 2**20)
            self._stop.wait(0.2)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def run(cfg: Config, label: str, codes: list[str] | None, rep: int = 1, base_run_id: int | None = None) -> int:
    conn = connect()
    if conn.execute("SELECT COUNT(*) FROM eval_questions").fetchone()[0] == 0:
        load_questions(conn)
    questions = conn.execute("SELECT * FROM eval_questions ORDER BY id").fetchall()
    if codes:
        questions = [q for q in questions if q["code"] in codes]
    base = {}
    if base_run_id:
        base = {r["eval_question_id"]: r["query_id"] for r in
                conn.execute("SELECT eval_question_id, query_id FROM eval_results WHERE eval_run_id = ?", (base_run_id,))}
    config = {**cfg.as_dict(), "chunk_size": settings.chunk_size, "rerank": "off", "temperature": "API 기본값(미지정)",
              "thinking": "off", "max_tokens": gen.MAX_TOKENS, "prompt_version": settings.prompt_version,
              "answer_cache": "off"}
    with conn:
        run_id = conn.execute(
            "INSERT INTO eval_runs(retriever, label, started_at, config_json, rep, base_run_id) VALUES (?, ?, ?, ?, ?, ?)",
            (cfg.retriever, label, datetime.now().isoformat(timespec="seconds"),
             json.dumps(config, ensure_ascii=False), rep, base_run_id),
        ).lastrowid
    with RamSampler() as ram:
        for i, q in enumerate(questions, 1):
            res = answer(conn, q["text"], cfg, source="eval", reuse_query_id=base.get(q["id"]))
            with conn:
                conn.execute("INSERT INTO eval_results(eval_run_id, eval_question_id, query_id) VALUES (?, ?, ?)",
                             (run_id, q["id"], res.query_id))
            print(f"  [{i}/{len(questions)}] {q['code']} route={res.route} refused={res.refuse_reason or '-'} "
                  f"{res.latency_ms / 1000:.1f}s", flush=True)
    with conn:
        cfg_id = conn.execute(
            """SELECT a.index_config_id FROM eval_results e JOIN answers a ON a.query_id = e.query_id
               WHERE e.eval_run_id = ? AND a.index_config_id IS NOT NULL LIMIT 1""", (run_id,)).fetchone()
        conn.execute("UPDATE eval_runs SET finished_at = ?, peak_ram_mb = ?, index_config_id = ? WHERE id = ?",
                     (datetime.now().isoformat(timespec="seconds"), round(ram.peak, 1),
                      cfg_id[0] if cfg_id else None, run_id))
    score(conn, run_id)
    conn.close()
    return run_id


# ---------- 채점 ----------

def score(conn, run_id: int, tau: float | None = None) -> None:
    """질문별 채점. tau를 주면 기록한 1위 코사인으로 거절 ①을 다시 매긴다(생성 재호출 없음)."""
    run = conn.execute("SELECT * FROM eval_runs WHERE id = ?", (run_id,)).fetchone()
    cfg = json.loads(run["config_json"])
    top_k = cfg["top_k"]
    rows = conn.execute(
        """SELECT e.id AS rid, e.query_id, q.*, a.text AS answer, a.refused, a.refuse_reason, qu.predicted_qtype
           FROM eval_results e JOIN eval_questions q ON q.id = e.eval_question_id
           JOIN answers a ON a.query_id = e.query_id JOIN queries qu ON qu.id = e.query_id
           WHERE e.eval_run_id = ?""", (run_id,)).fetchall()
    gold_all = {}
    for g in conn.execute("SELECT eval_question_id, group_no, gold_span FROM eval_gold"):
        gold_all.setdefault(g["eval_question_id"], {}).setdefault(g["group_no"], []).append(g["gold_span"])
    with conn:
        for r in rows:
            hits = [dict(h) for h in conn.execute(
                """SELECT r.rank, r.method, r.dense_cos, r.cited_marker, c.text FROM retrievals r
                   JOIN chunks c ON c.id = r.chunk_id WHERE r.query_id = ? ORDER BY r.rank""", (r["query_id"],))]
            tools = [dict(t) for t in conn.execute("SELECT result_json FROM tool_calls WHERE query_id = ?", (r["query_id"],))]
            refused = bool(r["refused"])
            reason = r["refuse_reason"]
            if tau is not None and hits and hits[0]["dense_cos"] is not None and reason in (None, "low_cos"):
                refused = hits[0]["dense_cos"] < tau
                reason = "low_cos" if refused else None
            text = r["answer"] or ""
            gold = gold_all.get(r["id"], {})
            grank = gold_rank(gold, hits, bool(r["need_all"])) if hits else None
            num_markers = gen_markers(text)
            valid = [m for m in num_markers if m <= min(top_k, len(hits))]
            tool_markers = set(re.findall(r"\[(T\d+)\]", text))
            n_cites = len(num_markers) + len(tool_markers)
            n_valid = len(valid) + (len(tool_markers) if tools else 0)
            answered = not refused
            retrieval_on = cfg["retriever"] != "none"
            cite_valid = (n_valid / n_cites if n_cites else 0.0) if (answered and retrieval_on) else None
            cited_chunks = [h for h in hits if h["rank"] in valid]
            cite_grounded = None
            if answered and retrieval_on and gold and cited_chunks:
                spans = [s for v in gold.values() for s in v]
                cite_grounded = sum(any(span_matches(s, h["text"]) for s in spans) for h in cited_chunks) / len(cited_chunks)
            value_ok = None
            if r["expected_value"]:
                value_ok = int(answered and value_in(r["expected_value"], text))
            hallucinated = int((bool(r["expected_refusal"]) and answered) or (value_ok == 0 and answered))
            correct_ungrounded = None
            if r["route_gold"] in ("number", "schedule") and value_ok == 1:
                grounded = bool(tools) or any(value_in(r["expected_value"], h["text"]) for h in cited_chunks)
                correct_ungrounded = int(not grounded)
            modes = sorted({h["method"] for h in hits})
            conn.execute(
                """UPDATE eval_results SET gold_rank = ?, route_ok = ?, cite_valid = ?, cite_grounded = ?,
                       refusal_ok = ?, value_ok = ?, hallucinated = ?, correct_ungrounded = ?, actual_method = ?
                   WHERE eval_run_id = ? AND eval_question_id = ?""",
                (grank, int(r["predicted_qtype"] == r["route_gold"]), cite_valid, cite_grounded,
                 int(refused == bool(r["expected_refusal"])), value_ok, hallucinated, correct_ungrounded,
                 ",".join(modes) if modes else "none", run_id, r["id"]),
            )


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def _pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return xs[min(len(xs) - 1, max(0, round(q * (len(xs) - 1))))]


def metrics(conn, run_id: int, where: str = "1=1", tau: float | None = None) -> dict:
    """한 실행의 지표. where로 유형·표현차 부분집합을 고른다(새 실행 없이 나눠 센다)."""
    run = conn.execute("SELECT * FROM eval_runs WHERE id = ?", (run_id,)).fetchone()
    cfg = json.loads(run["config_json"])
    rows = [dict(r) for r in conn.execute(
        f"""SELECT q.code, q.qtype, q.expr_diff, q.expected_refusal, q.expected_value, e.*, a.refused, a.refuse_reason,
                   a.input_tokens, a.output_tokens, a.latency_ms, a.retrieval_ms,
                   (SELECT dense_cos FROM retrievals WHERE query_id = e.query_id AND rank = 1) AS cos1
            FROM eval_results e JOIN eval_questions q ON q.id = e.eval_question_id
            JOIN answers a ON a.query_id = e.query_id
            WHERE e.eval_run_id = ? AND q.exclude_from_agg = 0 AND {where}""", (run_id,))]
    for r in rows:
        if tau is not None and r["cos1"] is not None and r["refuse_reason"] in (None, "low_cos"):
            r["refused"] = int(r["cos1"] < tau)
    retrieval_on = cfg["retriever"] != "none"
    hit_rows = [r for r in rows if r["qtype"] in HIT_TYPES and not r["expected_refusal"]]
    ranks = [r["gold_rank"] for r in hit_rows]
    out_rows = [r for r in rows if r["expected_refusal"]]
    ans_rows = [r for r in rows if not r["expected_refusal"]]
    val_rows = [r for r in rows if r["expected_value"]]
    lat = [r["latency_ms"] / 1000 for r in rows]
    m = {
        "n": len(rows),
        "hit@3": _mean([int(x is not None and x <= 3) for x in ranks]) if retrieval_on and ranks else None,
        "hit@5": _mean([int(x is not None and x <= 5) for x in ranks]) if retrieval_on and ranks else None,
        "mrr": _mean([1 / x if x else 0 for x in ranks]) if retrieval_on and ranks else None,
        "n_hit": len(hit_rows),
        "route_acc": _mean([r["route_ok"] for r in rows]),
        "cite_valid": _mean([r["cite_valid"] for r in rows]),
        "cite_grounded": _mean([r["cite_grounded"] for r in rows]),
        "value_acc": _mean([int(not r["refused"]) * (r["value_ok"] or 0) for r in val_rows]) if val_rows else None,
        "n_value": len(val_rows),
        "notfound_acc": _mean([r["refused"] for r in out_rows]) if out_rows else None,
        "n_out": len(out_rows),
        "false_refusal": _mean([r["refused"] for r in ans_rows]) if ans_rows else None,
        "n_ans": len(ans_rows),
        "hallucinated": sum(int(not r["refused"]) and (r["expected_refusal"] or r["value_ok"] == 0) for r in rows),
        "correct_ungrounded": sum(r["correct_ungrounded"] or 0 for r in rows),
        "avg_input_tokens": _mean([r["input_tokens"] for r in rows]),
        "tokens_per_request": _mean([(r["input_tokens"] or 0) + (r["output_tokens"] or 0) for r in rows]),
        "latency_avg": _mean(lat),
        "latency_p50": _pct(lat, 0.5),
        "latency_p95": _pct(lat, 0.95),
        "retrieval_avg": _mean([r["retrieval_ms"] / 1000 if r["retrieval_ms"] is not None else None for r in rows])
        if retrieval_on else None,
        "peak_ram_mb": run["peak_ram_mb"],
    }
    modes: dict[str, int] = {}
    for r in rows:
        modes[r["actual_method"]] = modes.get(r["actual_method"], 0) + 1
    m["actual_methods"] = modes
    return m


def fmt(v, kind="ratio"):
    if v is None:
        return "해당 없음"
    if kind == "ratio":
        return f"{v:.2f}"
    if kind == "int":
        return str(int(v))
    if kind == "sec":
        return f"{v:.2f}초"
    if kind == "gb":
        return f"{v / 1024:.2f}GB"
    return f"{v:.0f}"


def hardware() -> str:
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except OSError:
        chip = platform.machine()
    return f"{chip}, RAM {psutil.virtual_memory().total / 2**30:.0f}GB, macOS {platform.mac_ver()[0]}"


def conditions(conn, run_id: int, common: bool = False) -> str:
    run = conn.execute("SELECT * FROM eval_runs WHERE id = ?", (run_id,)).fetchone()
    cfg = json.loads(run["config_json"])
    n_docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    n_q = conn.execute("SELECT COUNT(*) FROM eval_results WHERE eval_run_id = ?", (run_id,)).fetchone()[0]
    model = conn.execute(
        """SELECT a.model FROM eval_results e JOIN answers a ON a.query_id = e.query_id
           WHERE e.eval_run_id = ? AND a.model IS NOT NULL LIMIT 1""", (run_id,)).fetchone()
    return (f"측정 조건: 모델 {model[0] if model else '-'}(temperature {cfg['temperature']}, thinking {cfg['thinking']}, "
            f"max_tokens {cfg['max_tokens']}), 문서 {n_docs}개(md 46 + 수강가이드 hwp 1), 질문 {n_q}개"
            f"(C03 집계 제외), "
            + ("" if common else f"검색 {cfg['retriever']}/{cfg['method']}, 장치 {cfg['guards']}, "
               f"τ {cfg['tau'] if cfg['tau'] is not None else '없음'}, ")
            + f"top_k {cfg['top_k']}, 하드웨어 {hardware()}, 날짜 {run['started_at'][:10]}")


def table_rows(conn, run_id: int, tau: float | None = None) -> list[str]:
    head = "| 구분 | n | hit@5 | MRR | 값 정확도 | 찾지 못함 정확도 | 오거절률 | 지어낸 답 |\n|---|---|---|---|---|---|---|---|"
    lines = [head]
    for t in TYPES:
        m = metrics(conn, run_id, f"q.qtype = '{t}'", tau)
        lines.append(f"| {t} | {m['n']} | {fmt(m['hit@5'])} | {fmt(m['mrr'])} | {fmt(m['value_acc'])} | "
                     f"{fmt(m['notfound_acc'])} | {fmt(m['false_refusal'])} | {m['hallucinated']} |")
    for flag, name in ((1, "표현차 Y"), (0, "표현차 N")):
        m = metrics(conn, run_id, f"q.expr_diff = {flag}", tau)
        lines.append(f"| {name} | {m['n']} | {fmt(m['hit@5'])} | {fmt(m['mrr'])} | {fmt(m['value_acc'])} | "
                     f"{fmt(m['notfound_acc'])} | {fmt(m['false_refusal'])} | {m['hallucinated']} |")
    return lines


def report(run_id: int, tau: float | None = None) -> Path:
    conn = connect()
    run = conn.execute("SELECT * FROM eval_runs WHERE id = ?", (run_id,)).fetchone()
    m = metrics(conn, run_id, tau=tau)
    lines = [
        f"# 실행 {run_id}: {run['label'] or run['retriever']} (rep {run['rep']}"
        + (f", 1회차 {run['base_run_id']} 검색 재사용" if run["base_run_id"] else "") + ")",
        "",
        conditions(conn, run_id),
        "",
        "| 지표 | 값 |",
        "|---|---|",
        f"| hit@3 / hit@5 / MRR (규정·일정·다단계·충돌 {m['n_hit']}문항) | {fmt(m['hit@3'])} / {fmt(m['hit@5'])} / {fmt(m['mrr'])} |",
        f"| 분류 정확도 | {fmt(m['route_acc'])} |",
        f"| 인용 형식 유효율 / 인용 근거 일치율 | {fmt(m['cite_valid'])} / {fmt(m['cite_grounded'])} |",
        f"| 값 정확도 ({m['n_value']}문항) | {fmt(m['value_acc'])} |",
        f"| 찾지 못함 정확도 ({m['n_out']}문항) | {fmt(m['notfound_acc'])} |",
        f"| 오거절률 ({m['n_ans']}문항) | {fmt(m['false_refusal'])} |",
        f"| 지어낸 답 수 | {m['hallucinated']} |",
        f"| 맞았지만 근거 없음 | {m['correct_ungrounded']} |",
        f"| 평균 입력 토큰 / 요청당 토큰(입력+출력) | {fmt(m['avg_input_tokens'], 'n')} / {fmt(m['tokens_per_request'], 'n')} |",
        f"| 지연 평균 / p50 / p95 | {fmt(m['latency_avg'], 'sec')} / {fmt(m['latency_p50'], 'sec')} / {fmt(m['latency_p95'], 'sec')} |",
        f"| 검색 지연 평균 | {fmt(m['retrieval_avg'], 'sec')} |",
        f"| 피크 RAM(python+자식 minsync·node) | {fmt(m['peak_ram_mb'], 'gb')} |",
        f"| 실제 검색 방식(문항 수) | {', '.join(f'{k} {v}' for k, v in m['actual_methods'].items())} |",
        "",
        "## 유형별·표현차별",
        "",
        *table_rows(conn, run_id, tau),
        "",
        "인용 형식 유효율 = 답에 나온 [n]·[Tn] 중 실제로 전달한 번호의 비율(인용이 없으면 0). "
        "hit@k·MRR은 상위 10개 기록에서 §2-1 규칙(원래 gold 또는 G01 허용 문장, 공백 정규화 부분 문자열)으로 판정.",
    ]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"run_{run_id:03d}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    conn.close()
    return path


def main() -> None:
    p = argparse.ArgumentParser(description="평가 러너")
    p.add_argument("--load", action="store_true", help="질문·gold만 다시 적재")
    p.add_argument("--report", type=int, help="이미 실행한 run id의 표만 다시 쓴다")
    p.add_argument("--retriever", default="agent", choices=["none", "agent", "agent_cli", "self"])
    p.add_argument("--method", default="sparse")
    p.add_argument("--guards", default="off", choices=["on", "off"])
    p.add_argument("--top-k", type=int, default=settings.top_k)
    p.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    p.add_argument("--tau", type=float, default=settings.refuse_cos_tau)
    p.add_argument("--ids", help="쉼표로 문항 코드 제한(시험 실행)")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--reuse-retrieval-from", type=int, help="이 run의 retrievals를 다시 쓰고 생성만 다시 돈다")
    p.add_argument("--label")
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--decompose", default="off", choices=["on", "off"], help="다단계 질문 분해")
    a = p.parse_args()
    if a.chunk_size != settings.chunk_size:
        raise SystemExit("chunk-size는 CHUNK_SIZE 환경 변수로 적재한 값과 같아야 한다")
    if a.load:
        conn = connect()
        print("eval_questions=%d eval_gold=%d" % load_questions(conn))
        return
    if a.report:
        print(report(a.report, a.tau).relative_to(ROOT))
        return
    cfg = Config(retriever=a.retriever, method=a.method, guards=a.guards == "on", top_k=a.top_k, tau=a.tau,
                 timeout_s=a.timeout, decompose=a.decompose == "on")
    codes = a.ids.split(",") if a.ids else None
    label = a.label or f"{a.retriever}/{a.method}/guards {a.guards}"
    base = a.reuse_retrieval_from
    for i in range(a.repeat):
        t0 = time.perf_counter()
        if base is None:
            run_id = run(cfg, label, codes, rep=1)
            base = run_id
        else:
            conn = connect()
            done = conn.execute("SELECT COUNT(*) FROM eval_runs WHERE base_run_id = ?", (base,)).fetchone()[0]
            conn.close()
            run_id = run(cfg, label, codes, rep=done + 2, base_run_id=base)
        print(f"run {run_id} done in {time.perf_counter() - t0:.0f}s -> {report(run_id, a.tau).relative_to(ROOT)}")

if __name__ == "__main__":
    main()
