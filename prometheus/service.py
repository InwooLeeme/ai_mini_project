"""장애를 직접 일으킬 수 있는 데모 서비스. 한 파일로 payments-service와 cache-service를 모두 실행한다.

payments-service는 스스로 결제 요청을 만들어 보내고, 요청마다 cache-service를 호출한다.
켜져 있는 장애는 /fault로만 볼 수 있고 지표에는 넣지 않는다. 진단하는 쪽에 정답이 새지 않게 하기 위해서다.
"""
import asyncio
import hashlib
import os
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager, suppress

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

SERVICE = os.environ.get("SERVICE_NAME", "payments-service")
CACHE_URL = os.environ.get("CACHE_URL", "http://cache-service:8000")
CPU_LIMIT = float(os.environ.get("CPU_LIMIT_CORES", "0.5"))
MEMORY_LIMIT = int(os.environ.get("MEMORY_LIMIT_MB", "256")) * 1024 * 1024
REQUESTS_PER_SECOND = float(os.environ.get("REQUESTS_PER_SECOND", "5"))

FAULTS = {"payments-service": {"cpu-overload", "pool-exhaustion"},
          "cache-service": {"memory-leak", "slow-response", "outage"}}[SERVICE]
ENTRY_BYTES = 200 * 1024
MAX_ENTRIES = 50               # 정상일 때 캐시가 보관하는 항목 수
LEAK_STOP_RATIO = 0.95         # 컨테이너가 강제 종료되어 관측이 끊기기 전에 증가를 멈춘다
OVERLOAD_RATIO = 0.95          # CPU 한도 대비 목표 사용률
SLOW_SECONDS = 1.4             # 런북의 p95 기준 1.0초를 넘는 지연

POOL_SIZE = 5                  # 동시에 쓸 수 있는 DB 커넥션 수
QUERY_SECONDS = 0.02
SLOW_QUERY_SECONDS = 1.2       # 초당 5건이면 커넥션이 6개 필요해 풀이 모자란다
POOL_TIMEOUT_SECONDS = 1.0     # 커넥션을 이만큼 기다려도 얻지 못하면 실패로 처리한다

BUCKETS = (.005, .01, .025, .05, .1, .25, .5, .75, 1, 1.25, 1.5, 2, 2.5, 3, 5)
LATENCY = Histogram("http_request_duration_seconds", "요청 처리 시간", ["service"], buckets=BUCKETS)
DEPENDENCY_LATENCY = Histogram("dependency_request_duration_seconds", "다른 서비스를 호출하고 응답을 받기까지의 시간",
                               ["service", "depends_on"], buckets=BUCKETS)
REQUESTS = Counter("http_requests_total", "처리한 요청 수", ["service", "status"])
Gauge("service_cpu_limit_cores", "CPU 한도(코어)", ["service"]).labels(SERVICE).set(CPU_LIMIT)
Gauge("service_memory_limit_bytes", "메모리 한도(바이트)", ["service"]).labels(SERVICE).set(MEMORY_LIMIT)

if SERVICE == "payments-service":
    POOL_IN_USE = Gauge("db_pool_connections_in_use", "사용 중인 DB 커넥션 수", ["service"]).labels(SERVICE)
    Gauge("db_pool_connections_max", "DB 커넥션 풀 크기", ["service"]).labels(SERVICE).set(POOL_SIZE)
    pool = asyncio.Semaphore(POOL_SIZE)

cache: OrderedDict[str, bytes] = OrderedDict()
active: dict[str, float] = {}  # 장애 이름 → 자동으로 꺼질 시각(monotonic)


def is_active(fault: str) -> bool:
    return active.get(fault, 0) > time.monotonic()


def resident_bytes() -> int:
    with open("/proc/self/statm") as file:
        return int(file.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def store(key: str) -> None:
    """정상일 때는 오래된 항목을 지운다. 누수 장애에서는 지우지 않아 요청이 올 때마다 메모리가 는다."""
    if is_active("memory-leak"):
        if resident_bytes() < MEMORY_LIMIT * LEAK_STOP_RATIO:
            cache[f"{key}-{time.monotonic_ns()}"] = b"x" * ENTRY_BYTES
        return
    cache[key] = b"x" * ENTRY_BYTES
    while len(cache) > MAX_ENTRIES:
        cache.popitem(last=False)


def burn_cpu() -> None:
    """과부하 장애가 켜진 동안 0.1초마다 한도의 정해진 비율만큼 계산한다."""
    while True:
        if not is_active("cpu-overload"):
            time.sleep(0.2)
            continue
        window, spent = time.monotonic(), time.thread_time()
        while time.thread_time() - spent < 0.1 * CPU_LIMIT * OVERLOAD_RATIO:
            hashlib.sha256(b"payment" * 100).digest()
        time.sleep(max(0.0, 0.1 - (time.monotonic() - window)))


async def save_payment() -> None:
    """결제를 저장하는 쿼리. 장애에서는 쿼리가 커넥션을 오래 붙잡아 뒤의 요청이 풀에서 기다린다."""
    await asyncio.wait_for(pool.acquire(), POOL_TIMEOUT_SECONDS)
    POOL_IN_USE.inc()
    try:
        await asyncio.sleep(SLOW_QUERY_SECONDS if is_active("pool-exhaustion") else QUERY_SECONDS)
    finally:
        POOL_IN_USE.dec()
        pool.release()


async def send_traffic(client: httpx.AsyncClient) -> None:
    """응답을 기다리지 않고 일정한 간격으로 결제 요청을 보낸다. 느려져도 요청이 줄지 않아야 실제와 같다."""
    pending: set[asyncio.Task] = set()

    async def pay(number: int) -> None:
        with suppress(httpx.HTTPError):
            await client.post("http://127.0.0.1:8000/pay", params={"order": number % 40})

    number = 0
    while True:
        await asyncio.sleep(1 / REQUESTS_PER_SECOND)
        if len(pending) < 50:
            task = asyncio.create_task(pay(number := number + 1))
            pending.add(task)
            task.add_done_callback(pending.discard)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if SERVICE != "payments-service":
        yield
        return
    threading.Thread(target=burn_cpu, daemon=True).start()
    async with httpx.AsyncClient(timeout=5) as client:
        app.state.client = client
        traffic = asyncio.create_task(send_traffic(client))
        try:
            yield
        finally:
            traffic.cancel()


app = FastAPI(title=SERVICE, lifespan=lifespan)


@app.middleware("http")
async def measure(request: Request, call_next):
    """업무 요청만 잰다. 지표 수집과 상태 확인이 섞이면 지연 시간이 실제보다 짧아 보인다."""
    if request.url.path not in ("/pay", "/item"):
        return await call_next(request)
    started, status = time.perf_counter(), "500"
    try:
        response = await call_next(request)
        status = str(response.status_code)
        return response
    finally:
        LATENCY.labels(SERVICE).observe(time.perf_counter() - started)
        REQUESTS.labels(SERVICE, status).inc()


if SERVICE == "payments-service":
    @app.post("/pay")
    async def pay(request: Request, order: int):
        try:
            with DEPENDENCY_LATENCY.labels(SERVICE, "cache-service").time():  # 실패한 호출도 기다린 시간은 남긴다.
                response = await request.app.state.client.get(f"{CACHE_URL}/item", params={"key": order})
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise HTTPException(502, "cache-service 호출 실패") from error
        try:
            await save_payment()
        except TimeoutError as error:
            raise HTTPException(503, "DB 커넥션을 얻지 못함") from error
        return {"order": order, "status": "paid"}
else:
    @app.get("/item")
    async def item(key: str):
        refuse_during_outage()
        if is_active("slow-response"):
            await asyncio.sleep(SLOW_SECONDS)
        store(key)
        return {"key": key}


def refuse_during_outage() -> None:
    """중단 장애에서는 업무 요청과 지표 수집에 답하지 않는다. 장애를 끄는 주소와 상태 확인만 남긴다."""
    if is_active("outage"):
        raise HTTPException(503, "서비스 중단")


@app.get("/metrics")
async def metrics():
    refuse_during_outage()
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
async def health():
    return {"service": SERVICE}


class FaultRequest(BaseModel):
    name: str
    enabled: bool
    minutes: float = Field(default=15, gt=0, le=60)


@app.get("/fault")
async def faults():
    now = time.monotonic()
    return {name: round(until - now) for name, until in active.items() if until > now}


@app.post("/fault")
async def set_fault(fault: FaultRequest):
    """끄는 것을 잊어도 PC에 부하가 남지 않도록 정해진 시간이 지나면 자동으로 꺼진다."""
    if fault.name not in FAULTS:
        raise HTTPException(404, f"{SERVICE}에는 없는 장애입니다: {fault.name}")
    if fault.enabled:
        active[fault.name] = time.monotonic() + fault.minutes * 60
    else:
        active.pop(fault.name, None)
        if fault.name == "memory-leak":
            cache.clear()
    return await faults()
