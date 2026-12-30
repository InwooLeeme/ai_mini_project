"""Prometheus 응답을 모니터링 규약으로 바꾸는 과정과, 실패를 예제 값으로 숨기지 않는지 검사한다."""
import asyncio

import httpx
import pytest

from agent import monitoring
from agent.mcp_client import _monitoring_status
from agent.validation import healthy_answer, limited_answer, numeric_conditions, rule_issues
from agent.writer import build_writer_prompt, history_text

NOW = 1798610000.5


@pytest.fixture
def prometheus(monkeypatch):
    """지표 값과 알림을 정해 둔 Prometheus. 받은 요청을 돌려준다."""
    def start(values, alerts=(), respond=None, history=None, calls=None, others=None):
        requests = []

        def handle(request):
            requests.append(request)
            if respond:
                return respond(request)
            if request.url.path.endswith("query_range"):
                end = float(request.url.params["end"])
                return httpx.Response(200, json={"status": "success", "data": {"result": [
                    {"metric": {"__name__": f"service:{name}"},
                     "values": [[end - ago, str(value)] for ago, value in points]}
                    for name, points in (history or {}).items()]}})
            if "service_dependency" in request.url.params.get("query", ""):
                return httpx.Response(200, json={"status": "success", "data": {"result": [
                    {"metric": {"depends_on": name}, "value": [NOW, value]} for name, value in (calls or {}).items()]}})
            shown = next((v for name, v in (others or {}).items()
                          if f'"{name}"' in request.url.params.get("query", "")), values)
            data = {"alerts": list(alerts)} if request.url.path.endswith("alerts") else {"result": [
                {"metric": {"__name__": name}, "value": [NOW, value]} for name, value in shown.items()]}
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


def points(minutes, value, start=0.0):
    """현재(0초 전)부터 거슬러 올라가며 15초 간격으로 값을 만든다. 오래된 것부터 돌려준다."""
    return [(ago, value(ago)) for ago in range(int(minutes * 60), int(start) - 1, -15)]


def summary(samples, metric="cpu_percent"):
    return monitoring.summarize_history(metric, [(NOW - ago, value) for ago, value in samples], NOW)


@pytest.mark.parametrize("samples,minutes,past,whole", [
    (points(15, lambda ago: 98 if ago <= 240 else 3), 4.0, 3, False),
    (points(15, lambda ago: 98), 15.0, 98, True),
    (points(15, lambda ago: 90), 0.0, 90, False),                           # CPU는 90% 초과만 기준을 넘은 것
    (points(15, lambda ago: 50 if ago == 60 else 98), 0.8, 98, False),      # 잠깐이라도 내려가면 이어진 것이 아님
    (points(2, lambda ago: 98), 2.0, None, False),                          # 막 켠 서비스
    ([p for p in points(15, lambda ago: 98) if not 120 < p[0] < 300], 2.0, 98, False)])  # 수집이 끊김
def test_duration_counts_only_the_unbroken_recent_run(samples, minutes, past, whole):
    result = summary(samples)
    assert (result["above_threshold_minutes"], result["five_minutes_ago"], result["since_window_start"]) == (minutes, past, whole)


def test_memory_threshold_includes_exactly_ninety():
    assert summary(points(15, lambda ago: 90), "memory_percent")["above_threshold_minutes"] == 15.0


def test_old_or_missing_values_do_not_describe_the_present():
    assert summary(points(15, lambda ago: 98, start=60)) is None
    assert summary([]) is None and summary([(0, float("nan"))]) is None


HISTORY = {"cpu_percent": points(15, lambda ago: 97.8 if ago <= 360 else 3.1),
           "memory_percent": points(15, lambda ago: 24.6),
           "latency_p95_seconds": points(15, lambda ago: float("nan"))}


def test_history_reaches_the_writer_and_the_reviewer(prometheus):
    prometheus(metrics(cpu="97.8"), [alert("CPU 98% (threshold 80%)")], history=HISTORY)
    status = fetch()
    assert [item["metric"] for item in status["history"]] == ["cpu_percent", "memory_percent"]
    text = history_text(status)
    assert "CPU 5분 전 97.8% → 현재 97.8%, 기준 90% 초과가 6.0분 이어짐" in text and "메모리 5분 전 24.6%" in text
    collected = [{"source": "monitoring", "data": status},
                 {"source": "runbook", "data": "3. CPU가 90%를 넘고 지속되면 해당 인스턴스를 한 대 더 띄운다."}]
    assert text in build_writer_prompt("q", collected, None)[1]
    assert numeric_conditions(collected)[0]["observed_minutes"] == 6.0


def test_sample_data_has_no_history():
    assert "history" not in _monitoring_status({**asyncio.run(monitoring.fetch_status("web-01")), "history": []}, "web-01")


def observed(cpu, minutes, past, status="degraded", alerts=("CPU 98% (threshold 80%)",)):
    return [{"source": "monitoring", "data": {
        "system_name": "cache-service", "status": status, "cpu_percent": cpu, "memory_percent": 24.6,
        "last_checked": "2026-12-30T15:00:00", "alerts": list(alerts), "history": [
            {"metric": "cpu_percent", "current": cpu, "five_minutes_ago": past, "threshold": 90,
             "above_threshold_minutes": minutes, "since_window_start": False}]}}]


@pytest.mark.parametrize("claim,minutes,accepted", [
    ("CPU가 90%를 넘은 상태로 지속되고 있습니다", 6.0, True),
    ("CPU가 90%를 넘은 상태로 지속되고 있습니다", 0.0, False),
    ("CPU 3.1%에서 97.8%로 올랐습니다", 6.0, True),
    ("5분 전 CPU 3.1%였습니다", 6.0, True),
    ("현재 CPU 3.1%입니다", 6.0, False),
    ("CPU 7%에서 97.8%로 올랐습니다", 6.0, False)])
def test_rules_use_recorded_history(claim, minutes, accepted):
    issues = rule_issues(f"1) cache-service의 {claim}. 배포 여부를 확인하세요. 원인은 아직 모릅니다.",
                         observed(97.8, minutes, 3.1), ["cache-service"])
    assert ([issue.code for issue in issues] == []) is accepted


def test_healthy_answer_only_when_every_target_is_quiet():
    healthy = observed(3.0, 0.0, 3.1, status="healthy", alerts=())
    answer = healthy_answer(healthy, ["cache-service"])
    assert "현재 정상" in answer and "CPU 3.0%" in answer and "최근 기록" in answer
    assert rule_issues(answer, healthy, ["cache-service"]) == []
    assert healthy_answer(observed(97.8, 6.0, 3.1), ["cache-service"]) is None
    assert healthy_answer(observed(3.0, 0, 3, "healthy", ("새 알림",)), ["cache-service"]) is None
    assert healthy_answer(healthy, ["cache-service", "payments-service"]) is None and healthy_answer(healthy, []) is None


def slow_call(prometheus, call="1.488", cache=None, **options):
    """payments-service가 느리고, 그 시간의 대부분을 cache-service를 기다리는 데 쓰는 상황."""
    prometheus(metrics() | {"service:latency_p95_seconds": "1.49"},
               [alert("p95 latency 1.5s (threshold 1.0s)", "payments-service"), alert("p95 latency 1.5s (threshold 1.0s)")],
               calls={"cache-service": call},
               others={"cache-service": cache or metrics(cpu="1.4", memory="23.9") | {"service:latency_p95_seconds": "1.487"}},
               **options)
    return fetch("payments-service")


def test_called_service_and_waiting_time_are_reported(prometheus):
    [item] = slow_call(prometheus)["dependencies"]
    assert (item["system_name"], item["status"], item["call_p95_seconds"], item["latency_p95_seconds"]) == (
        "cache-service", "degraded", 1.49, 1.49)
    assert item["cpu_percent"] == 1.4 and item["alerts"] == ["p95 latency 1.5s (threshold 1.0s)"]


def test_writer_sees_the_called_service_and_its_numbers_are_not_mixed_up(prometheus):
    collected = [{"source": "monitoring", "data": slow_call(prometheus)}]
    facts = build_writer_prompt("q", collected, None)[1]
    assert "cache-service(상태=degraded): 이 서비스를 호출하고 기다린 시간 p95 1.49초" in facts
    draft = "1) payments-service 메모리 25.0%, cache-service 메모리 {}%입니다. 원인은 cache-service일 가능성이 높아 먼저 확인하세요."
    assert rule_issues(draft.format("23.9"), collected, ["payments-service"]) == []
    assert [i.code for i in rule_issues(draft.format("25.0"), collected, ["payments-service"])] == ["numeric"]


def test_no_traffic_is_not_reported_as_a_fast_call(prometheus):
    [item] = slow_call(prometheus, call="NaN")["dependencies"]
    assert item["call_p95_seconds"] is None
    assert "기다린 시간 p95 기록 없음" in build_writer_prompt("q", [{"source": "monitoring", "data": {
        **fetch("payments-service")}}], None)[1]


def test_stopped_dependency_is_visible_even_if_the_caller_looks_fine(prometheus):
    prometheus(metrics(), calls={"cache-service": "0.01"}, others={"cache-service": {"up": "0"}})
    collected = [{"source": "monitoring", "data": fetch("payments-service")}]
    answer = healthy_answer(collected, ["payments-service"])
    assert "주의" in answer and "cache-service(상태=down)" in answer and "수치 없음" in answer


def test_dependency_must_follow_the_same_contract():
    from agent.mcp_errors import MCPCallError
    status = asyncio.run(monitoring.fetch_status("web-01"))
    broken = {**asyncio.run(monitoring.fetch_status("cache-service")), "cpu_percent": 140}
    for bad in (broken, {"system_name": 1}, "cache-service"):
        with pytest.raises(MCPCallError):
            _monitoring_status({**status, "dependencies": [bad]}, "web-01")
    assert "dependencies" not in _monitoring_status({**status, "dependencies": []}, "web-01")


def test_recent_spike_is_remembered_after_it_is_over():
    result = summary(points(15, lambda ago: 100 if 270 <= ago <= 360 else 8.9))
    assert (result["above_threshold_minutes"], result["peak"], result["last_exceeded_minutes_ago"]) == (0.0, 100, 4.5)
    quiet = summary(points(15, lambda ago: 85))
    assert quiet["peak"] is None and quiet["last_exceeded_minutes_ago"] is None


def test_healthy_answer_mentions_a_recent_spike_without_advising_a_change():
    collected = observed(8.9, 0.0, 100.0, status="healthy", alerts=())
    collected[0]["data"]["history"][0] |= {"peak": 100.0, "last_exceeded_minutes_ago": 4.5}
    answer = healthy_answer(collected, ["cache-service"])
    assert "cache-service의 CPU가 4.5분 전까지 기준 90%를 넘었다가 내려왔습니다(최고 100.0%)" in answer
    assert "조치는 없습니다" in answer and "증설" not in answer and "재시작" not in answer
    assert rule_issues(answer, collected, ["cache-service"]) == []


@pytest.mark.parametrize("claim,accepted", [("CPU는 최고 100.0%였습니다", True), ("CPU는 최고 97.0%였습니다", False),
                                            ("현재 CPU 100.0%입니다", False)])
def test_only_the_recorded_peak_can_be_quoted(claim, accepted):
    collected = observed(8.9, 0.0, 8.8)
    collected[0]["data"]["history"][0] |= {"peak": 100.0, "last_exceeded_minutes_ago": 7.0}
    issues = rule_issues(f"1) cache-service의 {claim}. 배포 여부를 확인하세요. 원인은 아직 모릅니다.", collected, ["cache-service"])
    assert ([issue.code for issue in issues] == []) is accepted


def stopped_cache(prometheus):
    prometheus(metrics(), [alert("error rate 100% (threshold 5%)", "payments-service")],
               calls={"cache-service": "0.01"}, others={"cache-service": {"up": "0"}})
    return [{"source": "monitoring", "data": fetch("payments-service")}]


def write_without_runbook(collected, reason="missing_procedure"):
    from types import SimpleNamespace
    from unittest.mock import patch
    from agent.graph import write_node
    asked = []

    class Writer:
        async def write(self, query, facts, attempt, feedback, on_token=None):
            asked.append(build_writer_prompt(query, facts, feedback)[1])
            return "모델이 쓴 진단", {"usd": 0.0}
    state = {"query": "q", "collected": collected, "events": [], "resolved_targets": ["payments-service"],
             "retrieval": {"document_ids": [], "reason": reason}}
    with patch("agent.graph.get_stream_writer", return_value=lambda event: None):
        return asyncio.run(write_node(state, SimpleNamespace(quality_llm=Writer()))), asked


def test_observed_fault_is_diagnosed_even_without_a_runbook(prometheus):
    result, [facts] = write_without_runbook(stopped_cache(prometheus))
    assert result["draft"] == "모델이 쓴 진단" and "validation_status" not in result  # 검증을 거쳐야 한다.
    assert "cache-service(상태=down)" in facts and "맞는 절차를 찾지 못함" in facts


def test_stopped_dependency_is_not_hidden_when_the_answer_is_limited(prometheus):
    result, asked = write_without_runbook(stopped_cache(prometheus), "retrieval_failed")
    assert asked == [] and "cache-service(상태=down)" in result["draft"]
