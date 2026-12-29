"""후속 질문이 이전 진단의 대상과 증상을 이어받되, 추측하지 않고 다시 조회하는지 확인한다."""
import pytest
from fastapi.testclient import TestClient

from agent.session_store import LastDiagnosis, SqliteSessionStore
from agent.targets import resolve_followup
from test_app_runtime import make_test_app
from test_target_confirmation import monitored, send

FIRST = "payments-service CPU 급증 원인 진단해줘"
ONE, TWO = ("payments-service",), ("payments-service", "cache-service")


def confirmation(response):
    return next((e for e in response["events"] if e["type"] == "TargetConfirmationRequired"), None)


@pytest.fixture
def chat():
    """작성 모델이 받은 질문도 함께 기록한다."""
    app, store, _ = make_test_app()
    with TestClient(app) as client:
        writer, queries = app.state.deps.quality_llm, []
        original = writer.write

        async def write(query, *args, **kwargs):
            queries.append(query)
            return await original(query, *args, **kwargs)

        writer.write = write
        yield client, store, queries, app


@pytest.mark.parametrize("query,previous,targets,suggestions", [
    ("그 서비스 조치 방법 알려줘", ONE, ONE, ()),
    ("해당 시스템은 어때?", ONE, ONE, ()),
    ("그 서비스들 비교해줘", TWO, TWO, ()),
    ("그 서비스 조치 방법 알려줘", TWO, (), TWO),
    ("조치 방법 더 알려줘", ONE, (), ONE),
])
def test_followup_reuses_or_suggests_previous_targets(query, previous, targets, suggestions):
    result = resolve_followup(query, previous)
    assert (result.targets, result.suggestions) == (targets, suggestions)


@pytest.mark.parametrize("query", [
    "다른 서비스는 어때?", "나머지 시스템 상태 알려줘", "그 서비스 말고 원인 진단", "cache-service 원인 진단",
    "그 서비스와 cache-service 비교", "결제 서비스 원인 진단", "foo-service 원인 진단",
    "그 서비스 알려줘서 고마워요", "안녕하세요"])
def test_unrelated_or_explicit_question_does_not_inherit(query):
    assert resolve_followup(query, ONE) is None


@pytest.mark.parametrize("stream", [False, True])
def test_reference_investigates_same_system_again_with_previous_symptom(chat, stream):
    client, _, queries, _ = chat
    send(client, FIRST)
    result = send(client, "그 서비스는 어떻게 해야 해?", stream=stream)
    assert monitored(result) == ["payments-service"]
    assert any(e["type"] == "PreviousTargetReused" for e in result["events"])
    assert "맥락 참고용" in queries[-1] and FIRST in queries[-1]
    # 증상이 없는 후속 질문이 이어져도 처음의 증상을 잃지 않는다.
    send(client, "그 서비스 더 자세히 알려줘")
    assert FIRST in queries[-1] and "어떻게 해야 해" not in queries[-1]


def test_new_symptom_is_not_mixed_with_previous_one(chat):
    client, store, queries, _ = chat
    send(client, FIRST)
    assert monitored(send(client, "그 서비스 메모리는 괜찮아?")) == ["payments-service"]
    assert "CPU" not in queries[-1]
    assert store.last_diagnosis("targets") == LastDiagnosis(ONE, "그 서비스 메모리는 괜찮아?")


def test_question_without_target_suggests_previous_then_continues(chat):
    client, _, queries, _ = chat
    send(client, FIRST)
    asked = send(client, "조치 방법 더 알려줘")
    assert confirmation(asked)["suggestions"] == ["payments-service"]
    assert not monitored(asked)
    assert monitored(send(client, "payments-service")) == ["payments-service"]
    assert "조치 방법" in queries[-1] and FIRST in queries[-1]
    # 추천과 다른 시스템을 고르면 이전 시스템의 증상을 옮기지 않는다.
    send(client, "조치 방법 더 알려줘")
    assert monitored(send(client, "cache-service")) == ["cache-service"]
    assert FIRST not in queries[-1]


def test_singular_reference_after_two_systems_asks(chat):
    client, *_ = chat
    send(client, "payments-service와 cache-service 장애 진단")
    asked = send(client, "그 서비스 조치 방법 알려줘")
    assert confirmation(asked)["suggestions"] == list(TWO)
    assert not monitored(asked)


def test_previous_comparison_is_not_repeated(chat):
    client, *_ = chat
    send(client, "payments-service와 cache-service 장애 원인 비교")
    result = send(client, "그 서비스들 조치 방법 알려줘")
    assert monitored(result) == list(TWO)
    assert not any(e["type"] == "AnalysisCompleted" for e in result["events"])


def test_threads_are_isolated_and_failed_diagnosis_is_the_latest(chat):
    client, _, _, app = chat
    send(client, FIRST)
    assert not monitored(send(client, "그 서비스 장애 진단", thread="other"))

    collector = app.state.deps.evidence_collector
    original = collector.collect

    async def broken(tasks):
        raise TimeoutError("모니터링 실패")

    collector.collect = broken
    assert client.post("/chat", json={
        "message": "cache-service 장애 진단", "thread_id": "targets"}).status_code == 503
    collector.collect = original
    assert monitored(send(client, "그 서비스 다시 진단해줘")) == ["cache-service"]


def test_runbook_title_request_keeps_its_own_path(chat):
    client, store, *_ = chat
    send(client, FIRST)
    result = send(client, "CPU 급증 대응 절차를 찾아줘")
    assert confirmation(result) is None
    assert store.last_diagnosis("targets").query == FIRST


def test_last_diagnosis_survives_reopening(tmp_path):
    path = tmp_path / "session.db"
    store = SqliteSessionStore(path)
    store.set_last_diagnosis("t", ["web-01"], "이전")
    store.set_last_diagnosis("t", list(TWO), "최근")
    store.close()
    store = SqliteSessionStore(path)
    assert store.last_diagnosis("t") == LastDiagnosis(TWO, "최근")
    assert store.last_diagnosis("none") is None
    store.close()
