"""인용 검증, 문턱.

거절 신호 ① 질문과 1위 근거의 bge-m3 코사인 < REFUSE_COS_TAU(Agent score는 1위를 1로 맞춘 상대값이라 쓰지 않음)
② 모델 NOT_FOUND(generate) ③ 인용 없음·전달하지 않은 번호·답의 숫자가 인용 근거에 없음.
"""

import os
import re
from functools import lru_cache

from app.config import settings


@lru_cache(maxsize=1)
def model():
    os.environ["HF_HUB_OFFLINE"] = "1"  # 캐시만 읽는다
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(settings.bge_m3_path, device="cpu")
    m.max_seq_length = 1024
    return m


def rank1_cos(question: str, text: str) -> float:
    q, d = model().encode([question, text], normalize_embeddings=True)
    return round(float(q @ d), 4)


_NUM = re.compile(r"\d+(?:\.\d+)?")
_IGNORE = [
    re.compile(r"\[T?\d+\]"),                       # 인용 번호
    re.compile(r"\d+\s*[~∼-]\s*\d+\s*줄|\d+\s*줄"),    # 문서 줄 번호(검색 결과 머리에 있음)
    re.compile(r"\b[A-Z]\d\d_\S+"),                 # 문서 파일명
    re.compile(r"0\d{1,2}-\d{3,4}-\d{4}"),          # 부서 대표 번호(문의처 고정 안내)
    re.compile(r"[①②③]"),
    # 프롬프트가 붙이게 한 기준 표시("2026학년도 2학기 기준"). 연도만 예외로 두고 학기를 빠뜨려 데모 1이 거절됐다
    re.compile(r"20\d\d\s*학년도(?:\s*[12]\s*학기)?\s*기준"),
]


def _numbers(text: str) -> set[str]:
    for pat in _IGNORE:
        text = pat.sub(" ", text)
    return set(_NUM.findall(text))


def citations_ok(answer: str, passed: list[dict], tools: list[dict], question: str = "") -> bool:
    nums = {int(m) for m in re.findall(r"\[(\d{1,2})\]", answer)}
    tmarks = set(re.findall(r"\[(T\d+)\]", answer))
    if not nums and not tmarks:
        return False
    if any(n < 1 or n > len(passed) for n in nums):
        return False
    if any(t not in {x["marker"] for x in tools} for t in tmarks):
        return False
    # 답에 나온 숫자·날짜가 인용한 청크(또는 도구 결과) 원문에 있어야 한다
    # 근거 = 인용한 청크 원문 + 그 청크와 함께 [n]으로 전달한 출처 머리(문서명·제목·절 제목·줄 번호)
    cited = [h for h in passed if h["marker"] in nums]
    heads = [f"{h.get('doc', '')} {h.get('title', '')} {h.get('heading', '')} {h.get('line_start') or ''} {h.get('line_end') or ''}"
             for h in cited]
    evidence = " ".join([h["text"] for h in cited] + heads + [t["text"] for t in tools] + [question])
    have = set(_NUM.findall(evidence))
    for n in _numbers(answer):
        if n in have or n.lstrip("0") in {x.lstrip("0") for x in have}:
            continue
        if re.fullmatch(r"20\d\d", n) and (n == "2026" or any(n in h["text"] for h in passed)):
            continue  # 기준 연도 표시("2026학년도 기준")
        return False
    return True
