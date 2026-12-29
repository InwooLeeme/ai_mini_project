"""모델 공급자 HTTP 호출의 공통 재시도 정책. 상태 코드 해석은 호출자가 담당한다."""
import asyncio

import httpx

RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_DELAY_SECONDS = 10.0


def _retry_delay(response: httpx.Response, default: float) -> float | None:
    """다시 시도하기 전 대기 시간. 재시도해도 소용없는 응답이면 None을 반환한다."""
    if response.status_code not in RETRY_STATUSES:
        return None
    if response.status_code == 429:
        try:
            if response.json()["error"]["code"] == "insufficient_quota":
                return None  # 잔액 부족은 기다려도 풀리지 않는다.
        except (ValueError, KeyError, TypeError):
            pass
    try:
        delay = float(response.headers["retry-after"])
    except (KeyError, ValueError):
        return default
    # 공급자가 요구한 시간보다 일찍 재시도하지 않고, 사용자를 오래 붙잡지도 않는다.
    return max(delay, 0.0) if delay <= MAX_DELAY_SECONDS else None


async def post_with_retry(client: httpx.AsyncClient, url: str, *, attempts: int = 3,
                          base_delay: float = 0.5, **kwargs) -> httpx.Response:
    """일시적인 상태 코드와 연결 끊김만 재시도한다.

    시간 초과는 이미 오래 기다린 뒤이므로 재시도하지 않는다. 마지막 응답은 성공
    여부와 관계없이 그대로 돌려주므로 호출자가 raise_for_status로 확인해야 한다.
    """
    for attempt in range(1, attempts + 1):
        delay = base_delay * 2 ** (attempt - 1)
        try:
            response = await client.post(url, **kwargs)
        except (httpx.NetworkError, httpx.RemoteProtocolError):
            if attempt == attempts:
                raise
        else:
            delay = _retry_delay(response, delay)
            if delay is None or attempt == attempts:
                return response
        await asyncio.sleep(delay)
    raise ValueError("attempts must be at least 1")
