"""요청 한 건의 모델 호출별 시간·토큰·실제 비용과 반려 사유를 모은다.

그래프와 검색기를 거치는 모든 호출에 수집기를 인자로 넘기지 않도록 ContextVar로 전달한다.
수집기는 요청당 하나의 객체라서 그래프가 만든 하위 태스크의 기록도 같은 곳에 모인다.
현재 단가와 토큰을 기록하는 백엔드는 claude뿐이다. 기존 cost_usd는 백엔드 비교용 가상 비용이다.
"""
import asyncio
import hashlib
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field

# 100만 토큰당 USD (입력, 출력, 캐시 읽기, 5분 캐시 쓰기). 2026-12-30 platform.claude.com 기준.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "claude-sonnet-5-6": (2.00, 10.00, 0.10, 2.50),
}
LONG_PROMPT_TOKENS = 100_000  # 이보다 긴 입력은 단가가 달라질 수 있어 비용을 계산하지 않는다.
_TOKEN_KEYS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def call_cost(model: str, usage: dict) -> float | None:
    """단가를 모르거나 사용량이 없으면 0으로 추정하지 않고 None을 돌려준다."""
    prices = PRICES.get(model)
    counts = [usage.get(key) for key in _TOKEN_KEYS]
    if prices is None or any(type(count) is not int for count in counts[:2]):
        return None
    counts = [count if type(count) is int else 0 for count in counts]
    if counts[0] + counts[2] + counts[3] > LONG_PROMPT_TOKENS:
        return None
    return sum(count * price for count, price in zip(counts, prices)) / 1_000_000


@dataclass
class ModelCall:
    stage: str
    model: str
    status: str = "ok"
    elapsed_ms: float = 0.0
    first_token_ms: float | None = None
    usage: dict = field(default_factory=dict)
    usd: float | None = None
    _started: float = field(default_factory=time.perf_counter, repr=False)

    def completed(self, usage: dict) -> None:
        """사용량을 끝까지 받은 호출만 비용을 계산한다. 거절되거나 잘린 답변도 청구되므로 포함한다."""
        self.usage, self.usd = usage, call_cost(self.model, usage)

    def token_received(self) -> None:
        if self.first_token_ms is None:
            self.first_token_ms = round((time.perf_counter() - self._started) * 1000, 1)

    def record(self) -> dict:
        result = asdict(self)
        del result["_started"], result["usage"]
        return result | {key: self.usage.get(key) for key in _TOKEN_KEYS[:2]}


class RunMetrics:
    def __init__(self):
        self._started = time.perf_counter()
        self.calls: list[ModelCall] = []
        self.rejections: list[dict] = []

    def observe(self, events: list[dict]) -> None:
        """검증 이벤트에서 반려 사유를 남긴다. 어떤 지적이 재작성 비용을 만드는지 보기 위해서다."""
        for event in events:
            if event.get("type") == "Validation":
                self.rejections += [
                    {"attempt": event["attempt"], "code": issue["code"],
                     "quote": issue["quote"], "reason": issue["evidence"]}
                    for issue in event.get("issues", [])]

    def record(self) -> dict:
        priced = [call.usd for call in self.calls if call.usd is not None]
        return {"elapsed_ms": round((time.perf_counter() - self._started) * 1000, 1),
                "usd": round(sum(priced), 6) if priced else None,
                "unpriced_calls": len(self.calls) - len(priced),
                "calls": [call.record() for call in self.calls], "rejections": list(self.rejections)}


_current: ContextVar[RunMetrics | None] = ContextVar("run_metrics", default=None)


def start_run() -> RunMetrics:
    metrics = RunMetrics()
    _current.set(metrics)
    return metrics


@contextmanager
def track_call(stage: str, model: str):
    """호출 하나를 잰다. 중간에 끊긴 호출도 남기되, 청구액을 알 수 없어 비용은 비워 둔다."""
    call = ModelCall(stage, model)
    try:
        yield call
    except asyncio.CancelledError:
        call.status = "cancelled"
        raise
    except Exception:
        call.status = "failed"
        raise
    finally:
        call.elapsed_ms = round((time.perf_counter() - call._started) * 1000, 1)
        if (metrics := _current.get()) is not None:
            metrics.calls.append(call)


def prompt_version() -> str:
    """작성·검증 지시나 코드 규칙이 바뀐 전후의 기록을 섞지 않고 비교하기 위한 식별자."""
    from .validation import REVIEW_INSTRUCTIONS, RULES_VERSION
    from .writer import build_writer_prompt
    text = build_writer_prompt("", [], None)[0] + REVIEW_INSTRUCTIONS + str(RULES_VERSION)
    return hashlib.sha256(text.encode()).hexdigest()[:8]
