"""모델 공급자 HTTP 호출의 공통 연결·재시도 정책. 상태 코드 해석은 호출자가 담당한다."""
import asyncio
from collections.abc import AsyncIterator
from weakref import WeakKeyDictionary

import httpx

RETRY_STATUSES = {429, 500, 502, 503, 504, 529}  # 529는 Claude API의 과부하 응답이다.
MAX_DELAY_SECONDS = 10.0

# 연결은 만든 이벤트 루프에서만 쓸 수 있으므로 루프마다 하나씩 둔다.
_clients: WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = WeakKeyDictionary()


class MissingAPIKeyError(RuntimeError):
    """API 키가 비어 있어 요청을 보낼 수 없다. 서버는 켤 때 키를 읽으므로 .env를 고친 뒤 다시 켜야 한다."""


def shared_client() -> httpx.AsyncClient:
    """원격 모델 호출이 TLS 연결을 재사용하도록 서버 수명 동안 같은 클라이언트를 돌려준다.

    호출자는 닫지 않는다. 서버 종료 시 close_shared_client가 한 번에 정리한다.
    """
    loop = asyncio.get_running_loop()
    client = _clients.get(loop)
    if client is None or client.is_closed:
        client = _clients[loop] = httpx.AsyncClient(
            timeout=120.0, limits=httpx.Limits(keepalive_expiry=60.0))
    return client


async def close_shared_client() -> None:
    client = _clients.pop(asyncio.get_running_loop(), None)
    if client is not None:
        await client.aclose()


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


async def _open_stream(client: httpx.AsyncClient, url: str, **kwargs) -> httpx.Response:
    """본문을 읽지 않은 응답을 돌려준다. 오류 응답은 재시도 판단을 위해 본문까지 읽고 닫는다."""
    response = await client.send(client.build_request("POST", url, **kwargs), stream=True)
    if response.is_error:
        await response.aread()
    return response


async def sse_data(response: httpx.Response) -> AsyncIterator[str]:
    """SSE 응답의 data 값을 차례로 돌려준다.

    aiter_lines는 본문에 섞인 U+2028 같은 문자에서도 줄을 끊어 JSON을 깨뜨리므로 개행만 기준으로 삼는다.
    """
    buffer = b""
    async for chunk in response.aiter_bytes():
        *lines, buffer = (buffer + chunk).split(b"\n")
        for line in lines:
            if line.startswith(b"data:"):
                yield line[5:].strip().decode()


async def post_with_retry(client: httpx.AsyncClient, url: str, *, attempts: int = 3,
                          base_delay: float = 0.5, stream: bool = False, **kwargs) -> httpx.Response:
    """일시적인 상태 코드와 연결 끊김만 재시도한다.

    시간 초과는 이미 오래 기다린 뒤이므로 재시도하지 않는다. 마지막 응답은 성공
    여부와 관계없이 그대로 돌려주므로 호출자가 raise_for_status로 확인해야 한다.
    stream=True이면 본문을 읽기 전의 응답을 돌려주며 호출자가 닫아야 한다. 이미 화면에
    보낸 글자가 중복되지 않도록 본문을 받기 시작한 뒤의 끊김은 재시도하지 않는다.
    """
    for attempt in range(1, attempts + 1):
        delay = base_delay * 2 ** (attempt - 1)
        try:
            response = await (_open_stream(client, url, **kwargs) if stream
                              else client.post(url, **kwargs))
        except (httpx.NetworkError, httpx.RemoteProtocolError):
            if attempt == attempts:
                raise
        else:
            delay = _retry_delay(response, delay)
            if delay is None or attempt == attempts:
                return response
        await asyncio.sleep(delay)
    raise ValueError("attempts must be at least 1")
