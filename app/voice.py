"""음성: Qwen TTS(qwen3-tts-flash)로 읽어 주기, Qwen ASR(qwen3-asr-flash)로 한국어 받아쓰기.

DashScope 국제 리전 네이티브 API를 QWEN_BASE_URL과 같은 호스트로 부른다. 키는 .env에서만 읽고
응답·로그·예외 메시지에 넣지 않는다.
"""

import json
import re
import urllib.error
import urllib.request
from urllib.parse import urlparse

from app.config import settings

TTS_MODEL = "qwen3-tts-flash"
ASR_MODEL = "qwen3-asr-flash"
TTS_VOICE = "Cherry"
MAX_TTS_CHARS = 500
TIMEOUT_S = 30


class VoiceError(RuntimeError):
    pass


def _endpoint() -> str:
    if not (settings.qwen_api_key and settings.qwen_base_url):
        raise VoiceError("Qwen 키 또는 주소가 설정되지 않았다")
    u = urlparse(settings.qwen_base_url)
    return f"{u.scheme}://{u.netloc}/api/v1/services/aigc/multimodal-generation/generation"


def _post(body: dict) -> dict:
    req = urllib.request.Request(
        _endpoint(), data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {settings.qwen_api_key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise VoiceError(f"Qwen 음성 API HTTP {e.code}") from None
    except (urllib.error.URLError, TimeoutError) as e:
        raise VoiceError(f"Qwen 음성 API 연결 실패({type(e).__name__})") from None


def speakable(text: str) -> str:
    """인용 번호·목록 기호·마크다운을 빼고 읽을 문장만 남긴다."""
    t = re.sub(r"\[T?\d{1,2}\]", "", text)
    t = re.sub(r"[①②③*#`]", "", t)
    t = re.sub(r"^\s*[-•]\s*", "", t, flags=re.M)
    t = re.sub(r"(답|근거)\s*:", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:MAX_TTS_CHARS]


def tts(text: str) -> bytes:
    """읽을 문장 → wav 바이트."""
    d = _post({"model": TTS_MODEL, "input": {"text": speakable(text), "voice": TTS_VOICE, "language_type": "Korean"}})
    url = ((d.get("output") or {}).get("audio") or {}).get("url")
    if not url:
        raise VoiceError("Qwen TTS 응답에 음성이 없다")
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as r:
        return r.read()


def stt(audio_data_uri: str) -> str:
    """data:audio/...;base64,... → 한국어 문장."""
    if not audio_data_uri.startswith("data:audio/"):
        raise VoiceError("오디오 data URI가 아니다")
    d = _post({
        "model": ASR_MODEL,
        "input": {"messages": [{"role": "system", "content": [{"text": ""}]},
                               {"role": "user", "content": [{"audio": audio_data_uri}]}]},
        "parameters": {"asr_options": {"language": "ko", "enable_itn": False}},
    })
    try:
        parts = d["output"]["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise VoiceError("Qwen ASR 응답 형식이 다르다") from None
    return "".join(p.get("text", "") for p in parts).strip()
