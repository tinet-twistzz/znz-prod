"""Agent 运行时配置与网络错误分类。"""

from __future__ import annotations

from contextvars import ContextVar
from functools import lru_cache
import os
from pathlib import Path
import httpx

try:
    import openai
except ImportError:  # pragma: no cover
    openai = None


ROOT = Path(__file__).resolve().parent.parent

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_LLM_MODEL = "deepseek-v4.1-flash-1017"
DEFAULT_TEACHER_MODEL = "qwen4-max"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "32768"))
DEFAULT_TIMEOUT = 300
MULTI_LABEL = os.getenv("MULTI_LABEL", "false").strip().lower() in {"1", "true", "yes"}
LLM_ENABLE_THINKING = os.getenv("LLM_ENABLE_THINKING", "false").strip().lower() in {"1", "true", "yes"}

_TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504}
ACCESS_DENIED_MAX_RETRIES = 5
MODEL_OVERRIDE_VAR: ContextVar[str | None] = ContextVar("MODEL_OVERRIDE_VAR", default=None)


@lru_cache(maxsize=1)
def _load_base_env() -> tuple[str, str]:
    """优先从项目本地环境加载阿里云百炼（OpenAI 兼容接口）API Key 和模型配置。"""
    # 优先查找项目根目录下的 .env.local 或 .env
    for candidate in (ROOT / ".env.local", ROOT / ".env", ROOT.parent.parent / ".env.local", ROOT.parent.parent / ".env"):
        if candidate.exists():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))

    api_key = (os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
    model_name = (os.getenv("LLM_MODEL") or DEFAULT_LLM_MODEL).strip()
    if not api_key:
        raise RuntimeError("未配置 DASHSCOPE_API_KEY 或 OPENAI_API_KEY 环境变量")
    return api_key, model_name


def load_agent_env() -> tuple[str, str]:
    api_key, base_model = _load_base_env()
    return api_key, MODEL_OVERRIDE_VAR.get() or base_model


def load_agent_base_url() -> str:
    _load_base_env()
    return (os.getenv("DASHSCOPE_BASE_URL") or os.getenv("OPENAI_BASE_URL") or DEFAULT_BASE_URL).strip()


load_agent_env.cache_info = _load_base_env.cache_info  # type: ignore[attr-defined]
load_agent_env.cache_clear = _load_base_env.cache_clear  # type: ignore[attr-defined]


def _iter_exception_chain(exc: BaseException):
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = cur.__cause__ or cur.__context__


def is_access_denied_error(exc: BaseException) -> bool:
    """判断异常是否为百炼 Access denied / HTTP 403 拒绝响应。"""
    for err in _iter_exception_chain(exc):
        if openai is not None and isinstance(err, openai.PermissionDeniedError):
            return True
        code = getattr(err, "status_code", None) or getattr(err, "code", None)
        if code == 403:
            return True
        text = str(err).lower()
        if "access denied" in text or "accessdenied" in text or "access_denied" in text:
            return True
        body = getattr(err, "body", None)
        if body is not None:
            body_text = str(body).lower()
            if "access denied" in body_text or "accessdenied" in body_text or "access_denied" in body_text:
                return True
    return False


def is_transient_model_error(exc: BaseException) -> bool:
    """判断模型调用失败是否属于瞬时网络/限流/服务端问题，值得原样退避重试。"""
    transient_markers = (
        " 429 ", " 500 ", " 502 ", " 503 ", " 504 ",
        "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "timed out",
        "APIConnectionError", "APITimeoutError", "RateLimitError", "SSL", "EOF",
    )
    for err in _iter_exception_chain(exc):
        if isinstance(err, (httpx.TimeoutException, httpx.TransportError, httpx.NetworkError)):
            return True
        if openai is not None:
            if isinstance(
                err,
                (
                    openai.APITimeoutError,
                    openai.APIConnectionError,
                    openai.RateLimitError,
                    openai.InternalServerError,
                ),
            ):
                return True
            if isinstance(err, openai.APIStatusError) and getattr(err, "status_code", None) in _TRANSIENT_STATUS_CODES:
                return True
        code = getattr(err, "status_code", None) or getattr(err, "code", None)
        if code in _TRANSIENT_STATUS_CODES:
            return True
        if any(marker in str(err) for marker in transient_markers):
            return True
    return False
