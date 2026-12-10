"""질문 분류(FR-11): rule / number / schedule / out. 규칙 기반."""

import re

# 학사 안내문 코퍼스 밖 주제: 로그인이 필요한 개인 정보, 다른 대학, 수집하지 않은 영역
_PERSONAL = re.compile(r"(내|제|나의)\s*(?:\d{4}-\d\s*학기\s*)?(성적|평점|학점\s*조회|학번|등수)")
_OTHER_UNIV = re.compile(r"([가-힣]{2,4})대(?:학교)?(?:는|은|의|에서|에선)")
_NOT_UNIV = {"조선", "단과", "공과", "의과", "치과", "사범", "대학원", "학과", "전공"}
_OFF_TOPIC = re.compile(r"장학금|등록금|기숙사|학식|셔틀|주차|동아리")

_NUMBER = re.compile(r"졸업(?:이수)?(?:최소)?\s*학점|졸업하려면.*학점|(?:교양|주전공)\S*\s*(?:학점|을|은)?.*몇\s*학점")
_NOT_NUMBER = re.compile(r"부전공|수료|신청|계절|최대")
_SCHEDULE = re.compile(r"언제|기간|며칠|날짜|\d+\s*월\s*\d+\s*일")


def classify(question: str) -> str:
    q = question.strip()
    if _PERSONAL.search(q) or _OFF_TOPIC.search(q):
        return "out"
    m = _OTHER_UNIV.search(q)
    if m and m.group(1) not in _NOT_UNIV:
        return "out"
    if _NUMBER.search(q) and not _NOT_NUMBER.search(q):
        return "number"
    if _SCHEDULE.search(q):
        return "schedule"
    return "rule"
