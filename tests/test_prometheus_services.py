"""데모 서비스의 장애가 의도한 현상만 만들고, 켜진 장애가 지표로 새지 않는지 Docker 없이 검사한다."""
import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

FOLDER = Path(__file__).resolve().parents[1] / "prometheus"


def load(name):
    spec = importlib.util.spec_from_file_location(f"prometheus_{name}", FOLDER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def service(monkeypatch):
    """서비스 이름별로 새로 불러온다. 지표는 전역에 등록되므로 매번 이전 등록을 지운다."""
    before = set(REGISTRY._collector_to_names)

    def clean():
        for collector in set(REGISTRY._collector_to_names) - before:
            REGISTRY.unregister(collector)

    def start(name):
        clean()
        monkeypatch.setenv("SERVICE_NAME", name)
        module = load("service")
        monkeypatch.setattr(module, "resident_bytes", lambda: 0)
        return module

    yield start
    clean()


def switch(client, name, enabled=True, **options):
    return client.post("/fault", json={"name": name, "enabled": enabled, **options})


def test_cache_keeps_a_bounded_number_of_items_unless_it_leaks(service):
    module = service("cache-service")
    client = TestClient(module.app)

    def request_items():
        for key in range(module.MAX_ENTRIES + 10):
            assert client.get("/item", params={"key": key}).status_code == 200
        return len(module.cache)

    assert request_items() == module.MAX_ENTRIES
    switch(client, "memory-leak")
    assert request_items() == request_items() - module.MAX_ENTRIES - 10
    switch(client, "memory-leak", False)
    assert len(module.cache) == 0 and request_items() == module.MAX_ENTRIES


def test_leak_stops_before_the_container_is_killed(service, monkeypatch):
    module = service("cache-service")
    client = TestClient(module.app)
    switch(client, "memory-leak")
    monkeypatch.setattr(module, "resident_bytes", lambda: int(module.MEMORY_LIMIT * .96))
    client.get("/item", params={"key": 1})
    assert len(module.cache) == 0


def test_fault_turns_off_by_itself(service, monkeypatch):
    module = service("cache-service")
    client = TestClient(module.app)
    assert switch(client, "slow-response", minutes=1).json() == {"slow-response": 60}
    now = module.time.monotonic()
    monkeypatch.setattr(module.time, "monotonic", lambda: now + 61)
    assert client.get("/fault").json() == {} and not module.is_active("slow-response")


@pytest.mark.parametrize("name", ["payments-service", "cache-service"])
def test_metrics_do_not_reveal_the_active_fault(service, name):
    module = service(name)
    client = TestClient(module.app)  # with 없이 열어 부하 스레드와 요청 생성은 시작하지 않는다.
    for fault in module.FAULTS:
        assert switch(client, fault).status_code == 200
    if name == "cache-service":
        assert client.get("/metrics").status_code == 503  # 중단 장애에서는 지표도 끊긴다.
        switch(client, "outage", False)
    metrics = client.get("/metrics").text
    assert f'service_memory_limit_bytes{{service="{name}"}}' in metrics
    assert "fault" not in metrics and not any(fault in metrics for fault in module.FAULTS)


@pytest.mark.parametrize("body,status", [
    ({"name": "cpu-overload", "enabled": True}, 404),
    ({"name": "memory-leak", "enabled": True, "minutes": 0}, 422),
    ({"name": "memory-leak", "enabled": True, "minutes": 61}, 422)])
def test_invalid_fault_is_refused(service, body, status):
    client = TestClient(service("cache-service").app)
    assert client.post("/fault", json=body).status_code == status
    assert client.get("/fault").json() == {}


def test_command_and_services_agree_on_faults(service):
    command = load("fault")
    declared = {(owner, command.NAMES.get(name, name)) for name, (owner, _) in command.FAULTS.items()}
    assert declared == {(owner, fault) for owner in command.SERVICES for fault in service(owner).FAULTS}


def test_start_and_stop_reach_the_owning_service(monkeypatch, capsys):
    command, sent = load("fault"), []
    monkeypatch.setattr(command, "request", lambda url, body=None: sent.append((url, body)))
    assert command.main(["start", "slow-cache", "--minutes", "5"]) == 0
    assert sent == [("http://127.0.0.1:9102/fault", {"name": "slow-response", "enabled": True, "minutes": 5})]
    sent.clear()
    assert command.main(["stop"]) == 0
    assert len(sent) == len(command.FAULTS) and not any(body["enabled"] for _, body in sent)
    with pytest.raises(SystemExit):
        command.main(["start", "slow-cache", "--minutes", "0"])


def test_status_explains_how_to_start_when_services_are_down(monkeypatch, capsys):
    command = load("fault")

    def refuse(url, body=None):
        raise command.urllib.error.URLError("refused")
    monkeypatch.setattr(command, "request", refuse)
    assert command.main(["status"]) == 1
    assert "docker compose -f prometheus/compose.yml up" in capsys.readouterr().err


def test_status_handles_values_not_collected_yet(monkeypatch, capsys):
    command = load("fault")

    def reply(url, body=None):
        if "/alerts" in url:
            return {"data": {"alerts": [
                {"labels": {"service": "cache-service"}, "state": state, "annotations": {"summary": state}}
                for state in ("firing", "pending")]}}
        if "/fault" in url:
            return {"slow-response": 30} if "9102" in url else {}
        value = "NaN" if "latency" in url else "42"
        return {"data": {"result": [{"metric": {"service": "cache-service"}, "value": [0, value]}]}}
    monkeypatch.setattr(command, "request", reply)
    assert command.main(["status"]) == 0
    output = capsys.readouterr().out
    assert "cache-service: CPU 42%, 메모리 42%, p95 지연 수집 안 됨" in output
    assert "알림: firing" in output and "pending" not in output
    assert "slow-cache(30초 뒤 꺼짐)" in output


def test_waiting_time_for_the_cache_is_measured(service, monkeypatch):
    module = service("payments-service")

    class Cache:
        async def get(self, url, params):
            raise module.httpx.ConnectError("응답 없음")
    module.app.state.client = Cache()
    assert TestClient(module.app).post("/pay", params={"order": 1}).status_code == 502
    metrics = TestClient(module.app).get("/metrics").text
    assert 'dependency_request_duration_seconds_count{depends_on="cache-service",service="payments-service"} 1.0' in metrics


def test_outage_stops_answers_but_can_still_be_turned_off(service):
    client = TestClient(service("cache-service").app)
    switch(client, "outage")
    assert [client.get(path).status_code for path in ("/item?key=1", "/metrics")] == [503, 503]
    assert switch(client, "outage", False).json() == {}
    assert [client.get(path).status_code for path in ("/item?key=1", "/metrics")] == [200, 200]


def test_slow_queries_run_out_of_connections(service, monkeypatch):
    module = service("payments-service")
    monkeypatch.setattr(module, "SLOW_QUERY_SECONDS", 0.2)
    monkeypatch.setattr(module, "POOL_TIMEOUT_SECONDS", 0.05)

    async def pay_at_once(count):
        return await module.asyncio.gather(*(module.save_payment() for _ in range(count)), return_exceptions=True)
    module.active["pool-exhaustion"] = module.time.monotonic() + 60
    results = module.asyncio.run(pay_at_once(module.POOL_SIZE + 2))
    assert [type(r) for r in results] == [type(None)] * module.POOL_SIZE + [TimeoutError] * 2
    assert module.POOL_IN_USE._value.get() == 0  # 실패한 요청이 커넥션을 돌려주지 않거나 두 번 돌려주지 않는다.
    assert module.pool._value == module.POOL_SIZE
