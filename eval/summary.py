"""eval/results/summary.md 생성(award_12 §00-3 칸).

줄 이름(eval_runs.label)으로 1회차(base_run_id 없음, 34문항)를 찾고, 그 1회차를 다시 쓴 2·3회차를 묶는다.
회차마다 달라지는 지표는 평균(최소~최대)과 ×n, hit@k·피크 RAM·지연은 1회차 값만 쓴다(QWEN_03 §2).

  uv run python -m eval.summary
"""

import json
import statistics

from app.db import connect
from eval.run_eval import RESULTS_DIR, TYPES, conditions, fmt, metrics

LINES = [
    "① Qwen 단독(검색 없음)",
    "②′ (참고) 키워드: AutoRAG Agent(MinSync BM25)",
    "② 희소 검색: AutoRAG Agent(MinSync sparse)",
    "③ 희소 검색 + 장치 3개: AutoRAG Agent(MinSync sparse)",
    "③ 수정 후(다단계에도 표 조회 도구): AutoRAG Agent(MinSync sparse) + 장치 3개",
    "④ + 의미 검색: AutoRAG Agent(MinSync hybrid)",
    "⑤ + Qwen 임베딩(text-embedding-v4)",
    "(참고) 서비스 경로: Agent lite retrieve(hybrid) + 장치 3개",
    "③ 인용 검증기 수정 후: AutoRAG Agent(MinSync sparse) + 장치 3개",
    "(참고) 서비스 경로 인용 검증기 수정 후: Agent lite retrieve(hybrid) + 장치 3개",
    "Ⓐ 질문 분해: ③ + 다단계 질문 분해(하위 질문 2개, Agent 호출 2회)",
    "(참고) 서비스 경로(질문 분해 포함): Agent lite retrieve(hybrid) + 장치 3개",
]
STATE_FILE = RESULTS_DIR / "state.json"   # τ, ④·⑤ 상태, 표 아래 메모


def state() -> dict:
    return json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.exists() else {}


def save_state(**kw) -> None:
    s = {**state(), **kw}
    STATE_FILE.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")


def runs_for(conn, label: str) -> list[int]:
    first = conn.execute(
        """SELECT r.id FROM eval_runs r WHERE r.label = ? AND r.base_run_id IS NULL AND r.finished_at IS NOT NULL
             AND (SELECT COUNT(*) FROM eval_results e WHERE e.eval_run_id = r.id) = 34
           ORDER BY r.id DESC LIMIT 1""", (label,)).fetchone()
    if not first:
        return []
    reps = [r["id"] for r in conn.execute(
        """SELECT r.id FROM eval_runs r WHERE r.base_run_id = ? AND r.finished_at IS NOT NULL
             AND (SELECT COUNT(*) FROM eval_results e WHERE e.eval_run_id = r.id) = 34 ORDER BY r.id""", (first["id"],))]
    return [first["id"], *reps]


def spread(values: list, kind: str = "ratio") -> str:
    vals = [v for v in values if v is not None]
    if not vals:
        return "해당 없음"
    if len(vals) == 1:
        return fmt(vals[0], kind)
    mean = statistics.mean(vals)
    if len(vals) == 2:
        return f"{fmt(mean, kind)} ({fmt(vals[0], kind)}, {fmt(vals[1], kind)})"
    return f"{fmt(mean, kind)} ({fmt(min(vals), kind)}~{fmt(max(vals), kind)})"


def line_metrics(conn, run_ids: list[int], tau: float | None) -> dict:
    first = run_ids[0]
    per = [metrics(conn, r, tau=tau) for r in run_ids]
    rule = metrics(conn, first, "q.qtype = '규정'", tau)
    num = [metrics(conn, r, "q.qtype = '숫자'", tau) for r in run_ids]
    return {"first": per[0], "per": per, "rule": rule, "num": num, "n": len(run_ids)}


def build() -> str:
    conn = connect()
    st = state()
    tau = st.get("tau")
    out = ["# 측정 요약(summary.md)", ""]
    out.append(f"④ 상태: {st.get('state4', '측정 전')} · ⑤ 상태: {st.get('state5', '측정 전')}")
    out.append("")
    out.append("| 구성 | RAM 피크 | 응답 p50 | 규정 hit@5 | 숫자 정확도 | 범위 밖 거절 | 오거절 | 지어낸 답 수 | 실행 id |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    found = {}
    for label in LINES:
        ids = runs_for(conn, label)
        if not ids:
            continue
        guards_on = json.loads(conn.execute("SELECT config_json FROM eval_runs WHERE id = ?", (ids[0],)).fetchone()[0])["guards"] == "on"
        lm = line_metrics(conn, ids, tau if guards_on else None)
        found[label] = (ids, lm, guards_on)
        f, per = lm["first"], lm["per"]
        num_note = "" if guards_on else " (도구 전)"
        out.append(
            f"| {label} ×{lm['n']} | {fmt(f['peak_ram_mb'], 'gb')} | {fmt(f['latency_p50'], 'sec')} | "
            f"{fmt(lm['rule']['hit@5'])} | {spread([m['value_acc'] for m in lm['num']])}{num_note} | "
            f"{spread([m['notfound_acc'] for m in per])} | {spread([m['false_refusal'] for m in per])} | "
            f"{spread([m['hallucinated'] for m in per], 'int')} | {', '.join(map(str, ids))} |"
        )
    out.append("")
    if found:
        first_ids = next(iter(found.values()))[0]
        out.append(conditions(conn, first_ids[0], common=True).replace("측정 조건:", "측정 조건(줄 공통):"))
        out.append("")
        out.append("1~2문항 차이는 우연일 수 있음. 검색은 1회, 반복 회차는 1회차 검색 결과를 다시 쓰고 답 생성만 다시 돌렸다. "
                   "규정 hit@5는 규정형 10문항, 숫자 정확도는 숫자형 6문항, 범위 밖 거절은 범위 밖 6문항, 오거절은 정답이 있는 27문항(C03 제외) 기준.")
        if tau is not None:
            out.append(f"τ(거절 ①, 1위 근거 bge-m3 코사인) = {tau}. {st.get('tau_note', '')}")
        out.append("")
        out.append("| 구성 | 요청당 토큰(입력+출력) | 평균 지연 | 검색 지연 | 맞았지만 근거 없음 | 지연 p95 | 실제 검색 방식(문항) |")
        out.append("|---|---|---|---|---|---|---|")
        for label, (ids, lm, _g) in found.items():
            f, per = lm["first"], lm["per"]
            counts = conn.execute("SELECT actual_method, COUNT(*) FROM eval_results WHERE eval_run_id = ? GROUP BY 1",
                                  (ids[0],)).fetchall()
            methods = ", ".join(f"{m} {n}/34" for m, n in counts)
            out.append(f"| {label} | {spread([m['tokens_per_request'] for m in per], 'n')} | {fmt(f['latency_avg'], 'sec')} | "
                       f"{fmt(f['retrieval_avg'], 'sec')} | {spread([m['correct_ungrounded'] for m in per], 'int')} | "
                       f"{fmt(f['latency_p95'], 'sec')} | {methods} |")
        out.append("")
        for note in st.get("notes", []):
            out.append(note)
        out.append("")
        for label, (ids, lm, guards_on) in found.items():
            out.append(f"## {label} — 유형별·표현차별 (1회차 실행 {ids[0]})")
            out.append("")
            out.append("| 구분 | n | hit@5 | MRR | 값 정확도 | 찾지 못함 정확도 | 오거절률 | 지어낸 답 |")
            out.append("|---|---|---|---|---|---|---|---|")
            t = tau if guards_on else None
            for name, where in [*[(x, f"q.qtype = '{x}'") for x in TYPES], ("표현차 Y", "q.expr_diff = 1"), ("표현차 N", "q.expr_diff = 0")]:
                m = metrics(conn, ids[0], where, t)
                out.append(f"| {name} | {m['n']} | {fmt(m['hit@5'])} | {fmt(m['mrr'])} | {fmt(m['value_acc'])} | "
                           f"{fmt(m['notfound_acc'])} | {fmt(m['false_refusal'])} | {m['hallucinated']} |")
            out.append("")
    out.extend(compare(conn, found, tau))
    for extra in st.get("appendix", []):
        out.append(extra)
    conn.close()
    return "\n".join(out) + "\n"


def _ok(conn, run_id: int, tau: float | None) -> dict[str, int]:
    """문항별 정답 여부. 범위 밖: 거절. 그 밖: 거절 안 함 + 값이 있으면 값 일치 + 검색 대상 유형이면 gold 5위 안."""
    out = {}
    for r in conn.execute(
        """SELECT q.code, q.qtype, q.expected_refusal, e.value_ok, e.gold_rank, a.refused, a.refuse_reason,
                  (SELECT dense_cos FROM retrievals WHERE query_id = e.query_id AND rank = 1) AS cos1
           FROM eval_results e JOIN eval_questions q ON q.id = e.eval_question_id JOIN answers a ON a.query_id = e.query_id
           WHERE e.eval_run_id = ? AND q.exclude_from_agg = 0""", (run_id,)):
        refused = r["refused"]
        if tau is not None and r["cos1"] is not None and r["refuse_reason"] in (None, "low_cos"):
            refused = int(r["cos1"] < tau)
        if r["expected_refusal"]:
            ok = int(bool(refused))
        else:
            hit_ok = r["qtype"] not in ("규정", "일정", "다단계", "충돌") or (r["gold_rank"] is not None and r["gold_rank"] <= 5)
            ok = int(not refused and r["value_ok"] != 0 and hit_ok)
        out[r["code"]] = ok
    return out


def compare(conn, found: dict, tau: float | None) -> list[str]:
    a = next((v for k, v in found.items() if k.startswith("③")), None)
    b = next((v for k, v in found.items() if k.startswith("④")), None)
    if not (a and b):
        return []
    ra, rb = a[0][0], b[0][0]
    out = ["## 핵심 비교: ③ 희소 검색 + 장치 3개 vs ④ + 의미 검색 (1회차 실행 %d vs %d, 같은 장치·같은 τ)" % (ra, rb), "",
           "| 구분 | n | hit@5 ③→④ | 값 정확도 ③→④ | 범위 밖 거절 ③→④ | 오거절 ③→④ | 정답 문항 ③→④ | 비고 |",
           "|---|---|---|---|---|---|---|---|"]
    oka, okb = _ok(conn, ra, tau), _ok(conn, rb, tau)
    codes = conn.execute("SELECT code, qtype, expr_diff FROM eval_questions WHERE exclude_from_agg = 0").fetchall()
    best = None
    for name, where, pick in [("전체", "1=1", lambda c: True),
                              *[(t, f"q.qtype = '{t}'", (lambda t: lambda c: c["qtype"] == t)(t)) for t in TYPES],
                              ("표현차 Y", "q.expr_diff = 1", lambda c: c["expr_diff"] == 1),
                              ("표현차 N", "q.expr_diff = 0", lambda c: c["expr_diff"] == 0)]:
        ma, mb = metrics(conn, ra, where, tau), metrics(conn, rb, where, tau)
        sel = [c["code"] for c in codes if pick(c)]
        na, nb = sum(oka.get(c, 0) for c in sel), sum(okb.get(c, 0) for c in sel)
        note = "우연일 수 있음" if abs(nb - na) <= 2 and na != nb else ("차이 없음" if na == nb else "")
        if name not in ("전체",) and (best is None or nb - na > best[1]):
            best = (name, nb - na)
        arrow = lambda k: f"{fmt(ma[k])}→{fmt(mb[k])}"
        out.append(f"| {name} | {ma['n']} | {arrow('hit@5')} | {arrow('value_acc')} | {arrow('notfound_acc')} | "
                   f"{arrow('false_refusal')} | {na}→{nb} | {note} |")
    gained = sorted(c for c in oka if okb.get(c) and not oka[c])
    lost = sorted(c for c in oka if oka[c] and not okb.get(c))
    fa, fb = metrics(conn, ra, tau=tau), metrics(conn, rb, tau=tau)
    out += ["",
            f"RAM 증가량 {(fb['peak_ram_mb'] - fa['peak_ram_mb']) / 1024:+.2f}GB, 지연 p50 증가량 {fb['latency_p50'] - fa['latency_p50']:+.2f}초, "
            f"검색 지연 평균 {fa['retrieval_avg']:.2f}초 → {fb['retrieval_avg']:.2f}초.",
            f"의미 검색을 더해 새로 맞힌 문항 {len(gained)}개({', '.join(gained) or '없음'}) / 오히려 틀린 문항 {len(lost)}개({', '.join(lost) or '없음'}).",
            ("의미 검색이 차이를 낸 유형: " + (f"{best[0]}(정답 문항 {best[1]:+d})" if best and best[1] > 0 else "차이 없음")
             + ". 34문항 표본이라 1~2문항 차이는 우연일 수 있음."),
            "정답 문항 = 범위 밖은 거절, 그 밖은 거절하지 않고 값이 있으면 값 일치, 검색 대상 유형(규정·일정·다단계·충돌)은 근거가 5위 안.", ""]
    return out


def write() -> None:
    path = RESULTS_DIR / "summary.md"
    path.write_text(build(), encoding="utf-8")
    print(path.relative_to(RESULTS_DIR.parent.parent))


if __name__ == "__main__":
    write()
