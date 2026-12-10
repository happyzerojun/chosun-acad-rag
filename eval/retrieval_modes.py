"""검색 단계만 비교(생성 없음): 같은 Agent 색인에 MinSync bm25·sparse·vector·hybrid 4모드.

hit@5·MRR·검색 지연 p50을 eval/results/retrieval_modes.md 표로 쓴다. README '검색 단계만 비교'에만 쓰고 발표 표에는 넣지 않는다.

  uv run python -m eval.retrieval_modes
"""

import statistics
from datetime import datetime

from app.db import connect
from app.retrieve import search
from eval.run_eval import HIT_TYPES, RESULTS_DIR, gold_rank, hardware

MODES = ["bm25", "sparse", "vector", "hybrid"]


def main() -> None:
    conn = connect()
    qs = conn.execute("SELECT * FROM eval_questions WHERE exclude_from_agg = 0 ORDER BY id").fetchall()
    gold = {}
    for g in conn.execute("SELECT eval_question_id, group_no, gold_span FROM eval_gold"):
        gold.setdefault(g["eval_question_id"], {}).setdefault(g["group_no"], []).append(g["gold_span"])
    rows = []
    for mode in MODES:
        ranks, lat, mode_ok, total = [], [], 0, 0
        for q in qs:
            r = search(q["text"], 10, {"retriever": "agent", "method": mode})
            lat.append(r.retrieval_ms / 1000)
            mode_ok += sum(h.mode == mode for h in r.hits)
            total += len(r.hits)
            if q["qtype"] in HIT_TYPES and not q["expected_refusal"]:
                hits = [{"rank": h.rank, "text": h.text} for h in r.hits]
                ranks.append(gold_rank(gold.get(q["id"], {}), hits, bool(q["need_all"])))
        rows.append((mode, statistics.mean(int(x is not None and x <= 5) for x in ranks),
                     statistics.mean(1 / x if x else 0 for x in ranks), statistics.median(lat), mode_ok, total, len(ranks)))
        print(mode, rows[-1][1:])
    out = [
        "# 검색 단계만 비교(생성 없음)",
        "",
        f"같은 Agent 색인(~/work/idx_eval, 문서 47개)에 MinSync `query --mode <모드> -k 10`. 질문 {len(qs)}개 중 "
        f"hit@5·MRR 대상 {rows[0][6]}문항(규정·일정·다단계·충돌). 하드웨어 {hardware()}, {datetime.now():%Y-%m-%d %H:%M}.",
        "",
        "| 모드 | hit@5 | MRR | 검색 지연 p50 | 결과 행의 mode 일치 |",
        "|---|---|---|---|---|",
        *[f"| {m} | {h:.2f} | {mrr:.2f} | {p50:.2f}초 | {ok}/{tot} |" for m, h, mrr, p50, ok, tot, _ in rows],
        "",
        "README '검색 단계만 비교'에만 쓴다. 발표 표에는 넣지 않는다. 1~2문항 차이는 우연일 수 있음.",
    ]
    (RESULTS_DIR / "retrieval_modes.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    conn.close()


if __name__ == "__main__":
    main()
