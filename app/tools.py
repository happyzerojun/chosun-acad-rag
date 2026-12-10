"""졸업학점·교육과정 조회(표 조회 도구).

질문에 있는 조건만 인자로 쓴다(QWEN_01 FR-04a). 없는 조건을 기본값으로 채우지 않는다.
- 입학년도 없음 → 연도별 행을 모두 돌려준다
- 학과 없음 → 조회하지 않고 '조건 필요: 학과'(질문 조건으로 행이 하나로 정해지면 그 행)
- 공과대학인데 공학인증 여부 없음 → 인증·비인증 두 행 모두
- 전공 유형(단일·복수) 없음 → 두 값 모두(행에 둘 다 있음)
"""

import csv
import re
from functools import lru_cache

from app.config import ROOT

GRAD_CSV = ROOT / "data" / "grad_min_credits_2022-2026.csv"
CURRICULUM_CSV = ROOT / "data" / "curriculum_ce_2026.csv"
CLARIFY_DEPT = ("조건 필요: 학과. 졸업이수학점은 입학년도와 학과(전공)마다 다릅니다. "
                "입학년도와 학과를 알려 주시면 해당 표 행으로 답하겠습니다.")

# 학생들이 쓰는 줄임말 → 표의 학과·단과대학 이름 일부
_DEPT_ALIASES = {
    r"컴공|컴퓨터\s*공학": "컴퓨터공학",
    r"인공지능": "인공지능",
    r"정보\s*보안": "정보보안",
}
_COLLEGE_ALIASES = {r"공대|공과\s*대학": "공과대학"}


@lru_cache(maxsize=1)
def grad_rows() -> list[dict]:
    with GRAD_CSV.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=1)
def curriculum_rows() -> list[dict]:
    with CURRICULUM_CSV.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def admission_year(q: str) -> int | None:
    m = re.search(r"(20\d\d)\s*(?:학년도|년)?\s*(?:이후\s*)?(?:입학|학번)", q) or re.search(r"(?<!\d)(\d\d)\s*학번", q)
    if not m:
        return None
    y = int(m.group(1))
    return y + 2000 if y < 100 else y


def _dept_filter(q: str):
    for pat, key in _DEPT_ALIASES.items():
        if re.search(pat, q):
            return ("unit", key)
    for pat, key in _COLLEGE_ALIASES.items():
        if re.search(pat, q):
            return ("college", key)
    units = {r["unit"] for r in grad_rows()}
    for unit in sorted(units, key=len, reverse=True):
        core = re.sub(r"\(.*?\)", "", unit).split()[-1] if unit else ""
        if len(core) >= 3 and core in q and core != "일반학과":
            return ("unit", core)
    return None


def _cert_filter(q: str) -> str | None:
    if re.search(r"비\s*인증", q):
        return "비인증"
    if re.search(r"공학\s*(?:교육\s*)?인증", q):
        return "인증"
    return None


def _fmt(r: dict) -> str:
    dual = (f", 복수전공 시 주전공 {r['dual_main_major_credits']}·복수전공 {r['dual_second_major_credits']}"
            if r["dual_main_major_credits"] not in ("", "-") else "")
    cond = f" {r['condition']}" if r["condition"] else ""
    college = f"{r['college']} " if r["college"] else ""
    return (f"{r['admission_year']}학년도 입학 {college}{r['unit']}{cond}: 졸업이수최소학점 {r['min_total_credits']}, "
            f"교양 {r['liberal_credits']}, 단일전공 시 전공 {r['single_major_credits']}·잔여 {r['single_residual_credits']}"
            f"{dual}")


def graduation_credits(q: str) -> tuple[list[dict], str | None]:
    year = admission_year(q)
    dept = _dept_filter(q)
    cert = _cert_filter(q)
    if dept is None:
        return [], CLARIFY_DEPT
    field, key = dept
    rows = [r for r in grad_rows() if key in r[field]]
    if year is not None:
        rows = [r for r in rows if int(r["admission_year"]) == year]
    if cert == "인증":
        rows = [r for r in rows if not r["condition"] or ("인증" in r["condition"] and "비인증" not in r["condition"])]
    elif cert == "비인증":
        rows = [r for r in rows if not r["condition"] or "비인증" in r["condition"]]
    if not rows:
        return [], None  # 표에 없는 조합이면 도구 없이 검색 근거로 답한다
    args = {"admission_year": year, field: key, "engineering_cert": cert,
            "major_type": "복수" if "복수" in q else ("단일" if "단일" in q else None)}
    return [{
        "tool": "graduation_credits",
        "args": args,
        "rows": rows,
        "doc_code": "B01",
        "title": "졸업이수최소학점표(입학년도별, CSV)",
        "text": "\n".join(_fmt(r) for r in sorted(rows, key=lambda r: r["admission_year"])),
    }], None


def course_credits(q: str) -> list[dict]:
    hits = [r for r in curriculum_rows() if len(r["course_ko"]) >= 3 and r["course_ko"] in q]
    if not hits:
        return []
    return [{
        "tool": "course_credits",
        "args": {"course": hits[0]["course_ko"]},
        "rows": hits,
        "doc_code": "A23",
        "title": "컴퓨터공학전공 교육과정(2026, CSV)",
        "text": "\n".join(f"{r['course_ko']}: {r['credits']}학점, {r['completion_type']}, {r['grade']}학년 {r['semester']}학기"
                          for r in hits),
    }]


def supporting(q: str) -> list[dict]:
    """다단계형(예: '2024학번 컴공 4학년 1학기 최소 몇 학점')의 보조 근거.
    입학년도와 학과가 질문에 모두 있을 때만 졸업학점 표 행을 돌려주고, 되묻지 않는다."""
    if admission_year(q) is None or _dept_filter(q) is None:
        return []
    results, _ = graduation_credits(q)
    return results


def lookup(q: str) -> tuple[list[dict], str | None]:
    """숫자형 질문의 표 조회. (도구 결과 목록, 되묻는 문장 또는 None)"""
    courses = course_credits(q)
    if courses and not re.search(r"졸업", q):
        return courses, None
    return graduation_credits(q)
