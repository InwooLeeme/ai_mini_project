"""Prometheus 응답을 모니터링 규약으로 바꾸는 과정과, 실패를 예제 값으로 숨기지 않는지 검사한다."""
import asyncio

import httpx
import pytest

from agent import monitoring
from agent.mcp_client import _monitoring_status
from agent.validation import limited_answer, rule_issues
from agent.writer import build_writer_prompt

NOW = 1798610000.5


@pytest.fixture
def prometheus(monkeypatch):
    """지표 값과 알림을 정해 둔 Prometheus. 받은 요청을 돌려준다."""
    def start(values, alerts=(), respond=None):
        requests = []

        def handle(request):
            requests.append(request)
            if respond:
                return respond(request)
            data = {"alerts": list(alerts)} if request.url.path.endswith("alerts") else {"result": [
                {"metric": {"__name__": name}, "value": [NOW, value]} for name, value in values.items()]}
            return httpx.Response(200, json={"status": "success", "data": data})
        original = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(handle), **kw))
        monkeypatch.setenv("MONITORING_BACKEND", "prometheus")
        return requests
    return start


def metrics(cpu="3.14", memory="24.96", up="1"):
    return {"up": up, "service:cpu_percent": cpu, "service:memory_percent": memory}


def alert(summary, service="cache-service", state="firing"):
    return {"labels": {"alertname": "HighMemory", "service": service}, "state": state,
            "annotations": {"summary": summary}}


def fetch(name="cache-service"):
    """MCP 클라이언트가 요구하는 응답 규약까지 통과한 값만 돌려준다."""
    return _monitoring_status(asyncio.run(monitoring.fetch_status(name)), name)


def test_live_values_are_rounded_and_healthy_without_alerts(prometheus):
    requests = prometheus(metrics())
    status = fetch()
    assert (status["status"], status["cpu_percent"], status["memory_percent"], status["alerts"]) == ("healthy", 3.1, 25.0, [])
    assert monitoring.datetime.fromisoformat(status["last_checked"]).timestamp() == NOW
    assert 'service="cache-service"' in next(r.url.params["query"] for r in requests if "query" in r.url.params)


def test_only_firing_alerts_of_the_service_are_reported(prometheus):
    prometheus(metrics(memory="94.8"), [
        alert("memory 95% (threshold 80%)"), alert("아직 기다리는 중", state="pending"),
        alert("다른 서비스", service="payments-service")])
    status = fetch()
    assert status["status"] == "degraded" and status["alerts"] == ["memory 95% (threshold 80%)"]


def test_usage_above_the_limit_stays_within_the_contract(prometheus):
    prometheus(metrics(cpu="100.7"))
    assert fetch()["cpu_percent"] == 100.0


def test_unresponsive_service_is_down_and_says_numbers_are_missing(prometheus):
    prometheus({"up": "0"}, [alert("service is not responding to monitoring")])
    status = fetch()
    assert status["status"] == "down" and "not available" in status["alerts"][-1]
    collected = [{"source": "monitoring", "data": status}]
    for text in (build_writer_prompt("q", collected, None)[1], limited_answer(collected, ["cache-service"])):
        assert "수치 없음" in text and "0.0%" not in text


def test_unregistered_service_is_unknown(prometheus):
    prometheus({})
    assert fetch("other-service")["status"] == "unknown"


@pytest.mark.parametrize("respond", [
    lambda request: httpx.Response(503),
    lambda request: httpx.Response(200, json={"status": "error"}),
    lambda request: (_ for _ in ()).throw(httpx.ConnectError("refused"))])
def test_failed_query_is_not_replaced_with_sample_values(prometheus, respond):
    prometheus({}, respond=respond)
    with pytest.raises((httpx.HTTPError, ValueError)):
        fetch()


def test_metrics_not_collected_yet_are_not_reported_as_zero(prometheus):
    prometheus({"up": "1", "service:memory_percent": "20"})
    with pytest.raises(ValueError, match="service:cpu_percent"):
        fetch()


def test_known_systems_follow_the_backend(monkeypatch):
    assert "auth-service" in monitoring.monitored_systems()
    monkeypatch.setenv("MONITORING_BACKEND", "prometheus")
    assert monitoring.monitored_systems() == {"payments-service", "cache-service"}
    monkeypatch.setenv("PROMETHEUS_SERVICES", "a-service, b-service,")
    assert monitoring.monitored_systems() == {"a-service", "b-service"}
    monkeypatch.setenv("MONITORING_BACKEND", "typo")
    with pytest.raises(ValueError, match="MONITORING_BACKEND"):
        monitoring.monitored_systems()


@pytest.mark.parametrize("claim,accepted", [
    ("모니터링 알림에 따르면 메모리 95%입니다", True),
    ("메모리 94.8%입니다", True),
    ("메모리 95%입니다", False),
    ("모니터링 알림에 따르면 메모리 96%입니다", False),
    ("모니터링 알림에 따르면 CPU 95%입니다", False)])
def test_quoting_an_alert_is_not_a_wrong_measurement(claim, accepted):
    """알림은 반올림한 값을 적는다. 출처를 밝힌 인용은 맞고, 현재 값처럼 쓰면 틀린 것이다."""
    collected = [{"source": "monitoring", "data": {
        "system_name": "cache-service", "status": "degraded", "cpu_percent": 2.0, "memory_percent": 94.8,
        "last_checked": "2026-12-30T15:00:00", "alerts": ["memory 95% (threshold 80%)"]}}]
    issues = rule_issues(f"1) cache-service의 {claim}. 추세는 미확인이며 확인이 필요합니다.", collected, ["cache-service"])
    assert ([issue.code for issue in issues] == []) is accepted
