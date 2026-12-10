"""README 표를 eval/results/summary.md 행에서 그대로 옮긴다(숫자를 손으로 옮기지 않아 불일치가 생기지 않게).

  uv run python -m eval.readme_tables   # README.md의 표 자리표시를 채운다
"""

import re

from app.config import ROOT

SUMMARY = ROOT / "eval" / "results" / "summary.md"
README = ROOT / "README.md"

TOP = ["① Qwen 단독", "②′ (참고)", "② 희소 검색", "③ 희소 검색 + 장치 3개: AutoRAG", "④ + 의미 검색",
       "⑤ + Qwen 임베딩", "Ⓐ 질문 분해", "(참고) 서비스 경로(질문 분해 포함)"]


def rows(md: str, head: str) -> list[list[str]]:
    start = md.index(head)
    out = []
    for line in md[start:].splitlines()[2:]:
        if not line.startswith("|"):
            break
        out.append([c.strip() for c in line.strip("|").split("|")])
    return out


def build() -> tuple[str, str]:
    md = SUMMARY.read_text(encoding="utf-8")
    main = rows(md, "| 구성 | RAM 피크 |")
    cost = {r[0]: r for r in rows(md, "| 구성 | 요청당 토큰")}
    method = {k: v[6] for k, v in cost.items()}

    def label(full: str) -> str:
        return re.sub(r" ×\d+$", "", full)

    top = ["| 구성 | RAM 피크 | 응답 p50 | 규정 hit@5 | 숫자 정확도 | 범위 밖 거절 | 오거절 | 지어낸 답 수 | 실제 검색 방식 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for key in TOP:
        r = next((x for x in main if x[0].startswith(key)), None)
        if r:
            top.append("| " + " | ".join(r[:8] + [method.get(label(r[0]), "")]) + " |")
    full = ["| 구성 | 요청당 토큰(입력+출력) | 평균 지연 | 검색 지연 | 맞았지만 근거 없음 | 지연 p95 | 실제 검색 방식 |",
            "|---|---|---|---|---|---|---|"]
    for r in cost.values():
        full.append("| " + " | ".join(r) + " |")
    all_rows = ["| 구성 | RAM 피크 | 응답 p50 | 규정 hit@5 | 숫자 정확도 | 범위 밖 거절 | 오거절 | 지어낸 답 수 | 실행 id |",
                "|---|---|---|---|---|---|---|---|---|"] + ["| " + " | ".join(r) + " |" for r in main]
    return "\n".join(top), "\n".join(all_rows) + "\n\n" + "\n".join(full)


def main() -> None:
    top, full = build()
    text = README.read_text(encoding="utf-8")
    text = re.sub(r"<!-- TOP -->.*?<!-- /TOP -->", lambda m: f"<!-- TOP -->\n{top}\n<!-- /TOP -->", text, flags=re.S)
    text = re.sub(r"<!-- FULL -->.*?<!-- /FULL -->", lambda m: f"<!-- FULL -->\n{full}\n<!-- /FULL -->", text, flags=re.S)
    README.write_text(text, encoding="utf-8")
    print("README 표 갱신")


if __name__ == "__main__":
    main()
