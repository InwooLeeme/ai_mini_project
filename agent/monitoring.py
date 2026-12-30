"""모니터링 수치를 가져오는 곳을 정한다: 고정 예제 파일(file, 기본) 또는 실행 중인 Prometheus(prometheus).

Prometheus 조회가 실패해도 예제 파일로 대신하지 않는다. 실제 장애를 옛날 숫자로 진단하게 되기 때문이다.
"""
import asyncio
import json
import os
import math
import operator
from datetime import datetime
from pathlib import Path

import httpx

SAMPLE_FILE = Path(__file__).resolve().parents[1] / "data/monitoring.json"
WINDOW_MINUTES = 15
STEP_SECONDS = 15
# 지표, 런북의 조치 기준, 비교 방법, 소수 자릿수
HISTORY = {"cpu_percent": (90, operator.gt, 1), "memory_percent": (90, operator.ge, 1),
           "latency_p95_seconds": (1.0, operator.gt, 2)}
TIMEOUT_SECONDS = 4  # MCP 호출 제한 10초 안에 재시도 없이 실패를 알린다.


def monitoring_backend() -> str:
    backend = os.environ.get("MONITORING_BACKEND") or "file"
    if backend not in ("file", "prometheus"):
        raise ValueError(f"MONITORING_BACKEND는 file 또는 prometheus여야 합니다: {backend}")
    return backend


def load_samples() -> dict:
    data = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError("모니터링 시스템 목록이 비어 있거나 잘못되었습니다")
    return data


def monitored_systems() -> frozenset[str]:
    """진단할 수 있는 시스템 이름. 서버를 켤 때 Prometheus가 꺼져 있어도 되도록 설정에서 읽는다."""
    if monitoring_backend() == "file":
        return frozenset(load_samples())
    names = os.environ.get("PROMETHEUS_SERVICES") or "payments-service,cache-service"
    return frozenset(name.strip() for name in names.split(",") if name.strip())


def _status(system: str, status: str, cpu: float, memory: float, checked: datetime, alerts: list[str]) -> dict:
    return {"system_name": system, "status": status, "cpu_percent": cpu, "memory_percent": memory,
            "last_checked": checked.isoformat(timespec="microseconds"), "alerts": alerts}


def _unknown(system: str) -> dict:
    return _status(system, "unknown", 0.0, 0.0, datetime.now(), [f"System '{system}' not found in monitoring"])


async def _get(client: httpx.AsyncClient, path: str, **params) -> dict:
    response = await client.get(path, params=params)
    response.raise_for_status()
    body = response.json()
    if body.get("status") != "success":
        raise ValueError("Prometheus가 조회에 실패했습니다")
    return body["data"]


def summarize_history(metric: str, samples: list[tuple[float, float]], now: float) -> dict | None:
    """최근 값들에서 5분 전 값과, 기준을 넘은 상태가 지금까지 끊기지 않고 이어진 시간을 구한다."""
    samples = [(at, value) for at, value in samples if math.isfinite(value)]
    if not samples or now - samples[-1][0] > 2 * STEP_SECONDS:
        return None  # 최근 값이 없으면 과거 기록으로 현재를 설명하지 않는다.
    threshold, exceeds, digits = HISTORY[metric]
    since, previous = None, None
    for at, value in reversed(samples):
        # 수집이 끊긴 구간은 기준을 넘었는지 알 수 없으므로 지속 시간에 포함하지 않는다.
        if not exceeds(value, threshold) or (previous is not None and previous - at > 2 * STEP_SECONDS):
            break
        since = previous = at
    earlier = [value for at, value in samples if abs(now - 300 - at) <= STEP_SECONDS]
    return {"metric": metric, "current": round(samples[-1][1], digits),
            "five_minutes_ago": round(earlier[-1], digits) if earlier else None, "threshold": threshold,
            "above_threshold_minutes": 0.0 if since is None else round((now - since) / 60, 1),
            "since_window_start": since is not None and since == samples[0][0]
            and now - since >= WINDOW_MINUTES * 60 - 2 * STEP_SECONDS}


async def _history(client: httpx.AsyncClient, system: str, now: float) -> list[dict]:
    data = await _get(client, "/api/v1/query_range", start=now - WINDOW_MINUTES * 60, end=now, step=STEP_SECONDS,
                      query=f'{{__name__=~"service:({"|".join(HISTORY)})", service={json.dumps(system)}}}')
    series = {row["metric"]["__name__"].removeprefix("service:"): row["values"] for row in data["result"]}
    summaries = [summarize_history(metric, [(float(at), float(value)) for at, value in series.get(metric, [])], now)
                 for metric in HISTORY]
    return [summary for summary in summaries if summary]


async def _prometheus_status(system: str) -> dict:
    url = os.environ.get("PROMETHEUS_URL") or "http://127.0.0.1:9090"
    selector = f'{{__name__=~"up|service:(cpu|memory)_percent", service={json.dumps(system)}}}'
    async with httpx.AsyncClient(base_url=url, timeout=TIMEOUT_SECONDS) as client:
        metrics, alerts = await asyncio.gather(
            _get(client, "/api/v1/query", query=selector), _get(client, "/api/v1/alerts"))
        # Docker의 시계는 PC와 어긋날 수 있어, 구간의 끝을 Prometheus가 답한 시각에 맞춘다.
        times = [float(row["value"][0]) for row in metrics["result"]]
        history = await _history(client, system, times[0]) if times else []
    values = {row["metric"]["__name__"]: row["value"] for row in metrics["result"]}
    if "up" not in values:
        return _unknown(system)
    checked = datetime.fromtimestamp(float(values["up"][0]))
    # 기준을 넘었지만 정해진 시간이 지나지 않은 알림(pending)은 아직 알림이 아니다.
    firing = [alert["annotations"].get("summary") or alert["labels"]["alertname"] for alert in alerts["alerts"]
              if alert["state"] == "firing" and alert["labels"].get("service") == system]
    if float(values["up"][1]) == 0:
        note = "CPU and memory are not available because the service does not respond"
        return _status(system, "down", 0.0, 0.0, checked, [*firing, note])
    missing = {"service:cpu_percent", "service:memory_percent"} - values.keys()
    if missing:
        raise ValueError(f"아직 수집되지 않은 지표가 있습니다: {', '.join(sorted(missing))}")
    # 사용률은 짧은 구간의 평균이라 한도를 조금 넘게 계산될 수 있다.
    cpu, memory = (min(100.0, round(float(values[f"service:{name}_percent"][1]), 1)) for name in ("cpu", "memory"))
    return _status(system, "degraded" if firing else "healthy", cpu, memory, checked, firing) | {"history": history}


async def fetch_status(system: str) -> dict:
    """시스템 하나의 현재 상태·CPU·메모리·알림을 돌려준다."""
    if monitoring_backend() == "prometheus":
        return await _prometheus_status(system)
    sample = load_samples().get(system)
    if sample is None:
        return _unknown(system)
    return _status(system, sample["status"], round(sample["cpu_base"], 1), round(sample["memory_base"], 1),
                   datetime.now(), sample.get("alerts", []))
