"""Qwen 호출, 인용 형식.

OpenAI 호환 엔드포인트를 openai SDK로 부른다. 키는 환경 변수(.env)에서만 읽고 로그에 찍지 않는다.
"""

import time
from dataclasses import dataclass
from functools import lru_cache

from openai import OpenAI

from app.config import settings

NOT_FOUND = "NOT_FOUND"
REFUSAL_TEXT = "학교 공식 안내에서 찾지 못했다."
REFUSAL_CONTACT = "문의: 학사팀 062-230-6065(A29 20줄, A28 65줄) 또는 소속 단과대학 교학팀(A30 66줄 목록)"
MAX_TOKENS = 1024  # 측정 조건에 적는다. temperature는 지정하지 않는다(API 기본값)
# 추론(thinking) 모드는 끈다: 켜면 1회 12~20초, 끄면 2초대이고 답 내용은 같았다(12/10 실측)
EXTRA_BODY = {"enable_thinking": False}

# 답변 프롬프트 항목 1~6(QWEN_04 §7 '답변 프롬프트 항목'). PROMPT_VERSION=v1
SYSTEM_PROMPT = """당신은 조선대학교 공식 공개 학사 안내문만 근거로 답하는 학사 안내 도우미다.

[도구 규칙]
- 학점 숫자(졸업이수학점·과목 학점)는 [표 조회] 결과에 있는 값만 쓴다. [표 조회] 결과가 없으면 학점 숫자를 추측하지 않는다.
- 규정·일정 문장은 아래 [검색 결과]의 번호 [n]이 붙은 내용만 근거로 쓴다.
- 질문에 없는 조건(입학년도·학과·전공 유형·공학인증 여부)을 기본값으로 채우지 않는다.

[금지]
- 근거가 없으면 다른 말 없이 정확히 NOT_FOUND 한 단어만 출력한다.
- 외부 지식, 다른 대학 규정, 추측을 쓰지 않는다. 개인 성적·학번을 요구하지 않는다.

[출력 형식]
① 답: 결론 한두 문장. "2026학년도 기준"처럼 기준을 표시한다.
② 근거: 문장마다 끝에 [n]을 붙인다(검색 결과 번호, 표 조회 결과는 [T1] 같은 번호). 문서명·줄 또는 표 출처를 적는다.
③ 마지막 줄: "최종 확인은 학사팀·학교 공지를 확인하세요."
- 문서끼리 내용이 다르면 최신 공지를 우선해 답하고, 다르다는 점을 함께 밝힌다.

[조건 누락]
- 입학년도가 없으면 연도별 값을 모두 보여 준다.
- 학과가 없으면, 질문 조건으로 표 행이 하나로 정해질 때만 그 값을 답하고, 여러 행이 남으면 "조건 필요: 학과"라고 되묻는다.
- 전공 유형(단일·복수)이 없으면 두 값을 모두 보여 준다.

[문의처]
- 근거 문서에 문의 줄(부서 대표 번호)이 있으면 답 끝에 그 번호를 원문 [n]과 함께 인용한다. 개인 연락처는 쓰지 않는다."""

# ① Qwen 단독(검색 없음): 근거 목록이 없으므로 인용 규칙을 빼고 같은 금지·형식 규칙만 둔다
SYSTEM_PROMPT_NO_RETRIEVAL = """당신은 조선대학교 학사 안내 도우미다. 검색 결과 없이 질문만 받는다.
- 조선대학교 학사 규정·일정에 대해 확실히 아는 내용만 답한다. 확실하지 않으면 다른 말 없이 정확히 NOT_FOUND 한 단어만 출력한다.
- 다른 대학 규정과 추측을 쓰지 않는다. 개인 성적·학번을 요구하지 않는다.
- 질문에 없는 조건(입학년도·학과·전공 유형)을 기본값으로 채우지 않는다.
- 출력: ① 답(결론 한두 문장, 기준 연도 표시) ③ 마지막 줄 "최종 확인은 학사팀·학교 공지를 확인하세요." """


@dataclass
class Generation:
    text: str
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float
    model: str
    error: str | None = None

    @property
    def not_found(self) -> bool:
        return self.error is None and self.text.strip().strip("`'\" .").startswith(NOT_FOUND)


@lru_cache(maxsize=4)
def client(timeout_s: float) -> OpenAI:
    if not (settings.qwen_api_key and settings.qwen_base_url and settings.qwen_chat_model):
        raise RuntimeError("QWEN_API_KEY·QWEN_BASE_URL·QWEN_CHAT_MODEL을 .env에 넣어야 한다")
    return OpenAI(api_key=settings.qwen_api_key, base_url=settings.qwen_base_url, timeout=timeout_s, max_retries=1)


def build_context(chunks: list[dict], tools: list[dict]) -> str:
    parts = []
    for t in tools:
        parts.append(f"[{t['marker']}] (표 조회: {t['title']})\n{t['text']}")
    for c in chunks:
        loc = f", {c['line_start']}~{c['line_end']}줄" if c.get("line_start") else ""
        parts.append(f"[{c['marker']}] (문서: {c['doc']} {c['title']}{loc} / {c['heading']})\n{c['text']}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[dict] | None, tools: list[dict] | None = None,
             timeout_s: float = 10.0) -> Generation:
    """chunks가 None이면 ① Qwen 단독(질문만). chunks/tools 항목: marker, doc, title, heading, text."""
    if chunks is None:
        messages = [{"role": "system", "content": SYSTEM_PROMPT_NO_RETRIEVAL},
                    {"role": "user", "content": question}]
    else:
        context = build_context(chunks, tools or []) or "(검색 결과 없음)"
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"[검색 결과]\n{context}\n\n[질문]\n{question}"}]
    model = settings.qwen_chat_model or ""
    t0 = time.perf_counter()
    try:
        resp = client(timeout_s).chat.completions.create(model=model, messages=messages, max_tokens=MAX_TOKENS, extra_body=EXTRA_BODY)
    except Exception as e:  # 타임아웃·HTTP 오류 모두 UPSTREAM_ERROR로 다룬다
        return Generation("", None, None, (time.perf_counter() - t0) * 1000, model, error=type(e).__name__)
    usage = resp.usage
    return Generation(
        text=(resp.choices[0].message.content or "").strip(),
        input_tokens=usage.prompt_tokens if usage else None,
        output_tokens=usage.completion_tokens if usage else None,
        latency_ms=(time.perf_counter() - t0) * 1000,
        model=resp.model or model,
    )


DECOMPOSE_PROMPT = """학사 질문을 답하려면 서로 다른 안내문 두 곳을 이어 봐야 할 수 있다.
질문을 검색하기 좋은 하위 질문 최대 2개로 나눠라. 입학년도·학과 같은 조건은 필요한 하위 질문에 그대로 넣는다.
JSON 문자열 배열 하나만 출력한다. 예: ["2024학번 컴퓨터공학과 졸업이수학점", "졸업이수학점 140학점 학과의 4학년 1학기 수강신청 학점"]"""


def decompose(question: str, timeout_s: float = 10.0) -> tuple[list[str], int, int]:
    """다단계 질문 → 하위 질문(최대 2개), 입력·출력 토큰. 실패하면 빈 목록."""
    import json
    try:
        resp = client(timeout_s).chat.completions.create(
            model=settings.qwen_chat_model or "", max_tokens=200, extra_body=EXTRA_BODY,
            messages=[{"role": "system", "content": DECOMPOSE_PROMPT}, {"role": "user", "content": question}])
    except Exception:
        return [], 0, 0
    text = (resp.choices[0].message.content or "").strip()
    text = text[text.find("["): text.rfind("]") + 1] if "[" in text else ""
    try:
        subs = [q.strip() for q in json.loads(text) if isinstance(q, str) and q.strip()][:2]
    except ValueError:
        subs = []
    u = resp.usage
    return subs, (u.prompt_tokens if u else 0), (u.completion_tokens if u else 0)
