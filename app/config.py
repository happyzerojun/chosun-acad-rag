"""환경 변수 로딩.

키와 설정은 저장소 루트의 .env(커밋하지 않음)에서 읽는다.
터미널에서 export한 값이 있으면 그 값이 먼저다. 빈 값으로 export된 변수는 없는 것으로 보고 .env 값을 쓴다.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent

for _key, _value in dotenv_values(ROOT / ".env").items():
    if _value and not os.environ.get(_key, "").strip():
        os.environ[_key] = _value


# 학교마다 바뀌는 값(이름·문의처·데모 데이터 문구·문서 폴더)은 config/school.json 하나에 둔다
SCHOOL_FILE = ROOT / "config" / "school.json"
SCHOOL: dict = json.loads(SCHOOL_FILE.read_text(encoding="utf-8")) if SCHOOL_FILE.exists() else {}


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name, "").strip()
    return value or default


def _path(name: str, default: str) -> Path:
    path = Path(_env(name, default)).expanduser()
    return path if path.is_absolute() else ROOT / path


@dataclass(frozen=True)
class Settings:
    qwen_api_key: str | None
    qwen_base_url: str | None
    qwen_chat_model: str | None
    qwen_embed_model: str | None
    embed_backend: str
    bge_m3_path: str
    agent_home: Path
    minsync_bin: Path
    minsync_dir: Path
    db_path: Path
    docs_dir: Path
    chunk_size: int
    retrieve_depth: int
    top_k: int
    method: str
    retriever: str
    guards: bool
    refuse_cos_tau: float | None
    prompt_version: str
    answer_cache: bool


def load_settings() -> Settings:
    # 거절 문턱: 단계 6(12/10)에서 τ 0.5/0.55/0.6 중 오거절이 늘지 않는 최대값 0.5로 정함(eval/results/summary.md)
    tau = _env("REFUSE_COS_TAU", "0.5")
    return Settings(
        qwen_api_key=_env("QWEN_API_KEY"),
        qwen_base_url=_env("QWEN_BASE_URL"),
        qwen_chat_model=_env("QWEN_CHAT_MODEL"),
        qwen_embed_model=_env("QWEN_EMBED_MODEL"),
        embed_backend=_env("EMBED_BACKEND", "local"),
        bge_m3_path=_env("BGE_M3_PATH", "BAAI/bge-m3"),
        agent_home=_path("AGENT_HOME", "~/work/idx_eval/home"),
        minsync_bin=_path("MINSYNC_BIN", "~/work/idx_eval/workspace/.autorag/bin/minsync"),
        minsync_dir=_path("MINSYNC_DIR", "~/work/idx_eval/workspace/.autorag/minsync"),
        db_path=_path("DB_PATH", "data/app.db"),
        docs_dir=_path("DOCS_DIR", SCHOOL.get("docs_dir", "data/docs")),
        chunk_size=int(_env("CHUNK_SIZE", "512")),
        retrieve_depth=int(_env("RETRIEVE_DEPTH", "10")),
        top_k=int(_env("TOP_K", "5")),
        method=_env("METHOD", "sparse"),
        retriever=_env("RETRIEVER", "agent_cli"),
        guards=_env("GUARDS", "on") == "on",
        refuse_cos_tau=float(tau) if tau else None,
        prompt_version=_env("PROMPT_VERSION", "v1"),
        answer_cache=_env("ANSWER_CACHE", "off") == "on",
    )


settings = load_settings()
