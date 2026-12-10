# chosun-acad-rag

조선대 학사 도우미(RAG). 공식 공개 학사 안내문을 근거로 인용하며 답한다.

2026-12-10 해커톤 개발 시간(13:00~17:40)에 만들고 있다. 실행 방법과 측정 결과는 개발을 마친 뒤 채운다.

## 설정

```
uv sync --python 3.12
cp .env.example .env   # 값을 채운다. .env는 커밋하지 않는다
```

앱은 `.env`에서 키와 설정을 읽는다. 터미널에서 export한 값이 있으면 그 값이 먼저다.

## 사용 모델

| 용도 | 모델·도구 |
|---|---|
| 답 생성 | Qwen `qwen3.7-plus`(OpenAI 호환 API, thinking off) |
| 검색 | AutoRAG Agent(서비스 /ask는 `lite retrieve`, 측정은 같은 색인의 MinSync sparse·hybrid) |
| 거절 판정(1위 근거 코사인) | `BAAI/bge-m3`(로컬) |
| ⑤ 의미 검색 임베딩 비교 | Qwen `text-embedding-v4`(API) |
| 음성 읽어 주기 | Qwen `qwen3-tts-flash`(실패하면 브라우저 TTS로 대체하고 화면에 표시) |
| 음성 질문 받아쓰기 | Qwen `qwen3-asr-flash`(실패하면 브라우저 Web Speech로 대체하고 화면에 표시) |

## 다른 학교에 붙이기

`config/school.json`과 문서 폴더만 바꾸면 같은 파이프라인을 다른 학교에 붙일 수 있다(다른 학교는 미측정). 화면의 학교 이름·문의처·데모 데이터 문구와 적재할 문서 폴더(`docs_dir`)를 이 파일 하나에서 읽는다.
