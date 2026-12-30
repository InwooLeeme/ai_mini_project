"""장애 채점의 정답 비교, 대기 간격, 뒷정리를 컨테이너와 모델 없이 검사한다."""
import json

import pytest

from evaluation import fault_diagnosis as subject
from prometheus import fault

ANSWERS = {s.name: {"service": s.service, "problem": s.problem, "action": s.actions[0]} for s in subject.SCENARIOS}


@pytest.fixture
def world(monkeypatch):
    """시간을 건너뛰는 가짜 시계와, 켜고 끈 장애·질문의 기록."""
    state = {"now": 0.0, "log": [], "active": set(), "found": None}

    def set_fault(name, enabled, minutes=15):
        if enabled:
            state["log"].append(("start", name, state["now"]))
            state["active"].add(name)
        elif name in state["active"]:
            state["log"].append(("stop", name, state["now"]))
            state["active"].discard(name)

    def ask(text):
        state["log"].append(("ask", text, state["now"]))
        return {"reply": next(iter(state["active"]), "normal"), "events": [{"type": "Validation", "status": "passed"}],
                "metadata": {"usage": {"usd": 0.04}}}
    monkeypatch.setattr(subject.time, "monotonic", lambda: state["now"])
    monkeypatch.setattr(subject.time, "sleep", lambda seconds: state.update(now=state["now"] + seconds))
    monkeypatch.setattr(fault, "set_fault", set_fault)
    monkeypatch.setattr(subject, "ask_agent", ask)
    monkeypatch.setattr(subject, "extract", lambda answer: (state["found"] or ANSWERS[answer], 0.005))
    return state


def test_every_fault_is_covered_and_questions_do_not_reveal_the_symptom():
    assert {s.fault for s in subject.SCENARIOS} == {None, *fault.FAULTS}
    for scenario in subject.SCENARIOS:
        text = subject.question(scenario)
        assert not any(word in text for word in ("메모리", "CPU", "느", "지연", "누수", "정상"))
    slow = next(s for s in subject.SCENARIOS if s.name == "slow-cache")
    assert slow.ask_about != slow.service


def test_all_scenarios_are_scored_and_no_fault_is_left_on(world):
    records = []
    assert subject.run(2, 10, records) is None
    assert len(records) == 8 and all(r["cause"] and r["action"] for r in records)
    assert world["active"] == set()


def test_previous_fault_is_out_of_the_history_before_the_next_question(world):
    subject.run(3, 10, [])
    stops = []
    for kind, _, at in world["log"]:
        if kind == "stop":
            stops.append(at)
        elif kind == "ask":
            earlier = [stop for stop in stops if stop < at]
            assert not earlier or at - earlier[-1] >= subject.QUARANTINE_SECONDS
    assert len(stops) == 9


@pytest.mark.parametrize("found,cause,action", [
    ({"service": "payments-service", "problem": "latency", "action": "investigate"}, False, True),
    ({"service": "cache-service", "problem": "latency", "action": "scale_out"}, True, False),
    ({"service": "unclear", "problem": "latency", "action": "investigate"}, False, True)])
def test_victim_is_not_accepted_as_the_cause(found, cause, action):
    slow = next(s for s in subject.SCENARIOS if s.name == "slow-cache")
    assert subject.score(slow, found) == {"cause": cause, "action": action}


def test_faults_are_stopped_when_the_agent_fails(world, monkeypatch):
    def fail(text):
        raise ConnectionError("서버 종료")
    monkeypatch.setattr(subject, "ask_agent", fail)
    with pytest.raises(ConnectionError):
        subject.run(1, 10, [])
    assert world["active"] == set()


def test_spending_limit_stops_before_the_next_fault(world):
    records = []
    assert "한도" in subject.run(1, 0.04, records)
    assert len(records) == 1 and sum(kind == "start" for kind, *_ in world["log"]) == 1


def test_nothing_starts_without_run(world, capsys):
    assert subject.main([]) == 0
    assert world["log"] == [] and "실행하지 않았습니다" in capsys.readouterr().out


@pytest.mark.parametrize("health,message", [
    ({"monitoring": "file", "llm_backend": "claude"}, "MONITORING_BACKEND"),
    ({"monitoring": "prometheus", "llm_backend": "fake"}, "LLM_BACKEND")])
def test_wrong_setup_is_refused_before_spending(monkeypatch, health, message):
    monkeypatch.setattr(fault, "request", lambda url, body=None: health)
    monkeypatch.setattr(fault, "query", lambda expression: dict.fromkeys(fault.SERVICES, 20.0))
    with pytest.raises(SystemExit, match=message):
        subject.check_ready()


def test_partial_results_are_saved_after_a_failure(world, monkeypatch, tmp_path, capsys):
    answers = iter([subject.ask_agent("payments-service"), None])

    def ask(text):
        if (reply := next(answers)) is None:
            raise ConnectionError("서버 종료")
        return reply
    world["found"] = ANSWERS["memory-leak"]
    monkeypatch.setattr(subject, "ask_agent", ask)
    monkeypatch.setattr(subject, "check_ready", lambda: None)
    monkeypatch.setattr(subject, "ROOT", tmp_path)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **kw: None)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    assert subject.main(["--run"]) == 1
    [saved] = (tmp_path / "evaluation/results").glob("fault-diagnosis-*.json")
    result = json.loads(saved.read_text(encoding="utf-8"))
    assert "서버 종료" in result["stopped"] and len(result["records"]) == 1
    assert "| memory-leak | 1/1 | 1/1 |" in capsys.readouterr().out


def test_grader_sees_only_the_answer(monkeypatch):
    import httpx
    from test_claude_backend import message
    sent = []

    def respond(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=message(json.dumps(ANSWERS["slow-cache"])))
    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(respond), **kw))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline")
    monkeypatch.delenv("CLAUDE_QUALITY_MODEL", raising=False)
    for _ in range(2):  # 호출마다 이벤트 루프가 새로 생겨도 이전 연결을 재사용하지 않아야 한다.
        found, usd = subject.extract("답변 본문")
        assert found == ANSWERS["slow-cache"] and usd > 0
    assert sent[0]["messages"] == [{"role": "user", "content": "답변 본문"}]
    assert "slow-cache" not in json.dumps(sent[0], ensure_ascii=False)
