"""장애 채점의 정답 비교, 대기 간격, 뒷정리를 컨테이너와 모델 없이 검사한다."""
import json

import pytest

from evaluation import fault_diagnosis as subject
from prometheus import fault


def right_answer(scenario):
    return {"state": scenario.state,
            "causes": [{"service": service, "problem": kinds[0]} for service, kinds in scenario.causes.items()],
            "actions": [{"service": service, "action": steps[0]} for service, steps in scenario.actions.items()]}


ANSWERS = {s.name: right_answer(s) for s in subject.SCENARIOS}


def named(name):
    return next(s for s in subject.SCENARIOS if s.name == name)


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
        return {"reply": "normal" if not state["active"] else next(s.name for s in subject.SCENARIOS
                                                                  if set(s.faults) == state["active"]), "events": [{"type": "Validation", "status": "passed"}],
                "metadata": {"usage": {"usd": 0.04}}}
    monkeypatch.setattr(subject.time, "monotonic", lambda: state["now"])
    monkeypatch.setattr(subject.time, "sleep", lambda seconds: state.update(now=state["now"] + seconds))
    monkeypatch.setattr(fault, "set_fault", set_fault)
    monkeypatch.setattr(subject, "ask_agent", ask)
    monkeypatch.setattr(subject, "clear_history", lambda: state["log"].append(("clear", None, state["now"])))
    monkeypatch.setattr(subject, "extract", lambda answer: (state["found"] or ANSWERS[answer], 0.005))
    return state


def test_every_fault_is_covered_and_questions_do_not_reveal_the_symptom():
    assert {name for s in subject.SCENARIOS for name in s.faults} == fault.FAULTS.keys()
    for scenario in subject.SCENARIOS:
        text = subject.question(scenario)
        assert not any(word in text for word in ("메모리", "CPU", "느", "지연", "누수", "정상", "중단", "커넥션"))
    for name in ("slow-cache", "cache-down"):
        assert named(name).ask_about not in named(name).causes


def test_all_scenarios_are_scored_and_no_fault_is_left_on(world):
    records = []
    assert subject.run(2, 10, records, tuple(s for s in subject.SCENARIOS if not s.recover_minutes)) is None
    assert len(records) == 14 and all(r["cause"] and r["action"] for r in records)
    assert world["active"] == set()


def test_previous_fault_is_erased_before_the_next_one(world):
    subject.run(3, 10, [])
    log, checked = world["log"], 0
    for index, (kind, _, at) in enumerate(log):
        if kind != "clear":
            continue
        stops = [when for name, _, when in log[:index] if name == "stop"]
        assert not stops or at - stops[-1] >= subject.SETTLE_SECONDS
        # 지운 뒤 다음 질문까지 5분 전 값이 쌓일 시간이 있고, 그 사이에 켠 장애는 그 상황의 것뿐이다.
        asked = next(when for name, _, when in log[index:] if name == "ask")
        assert asked - at >= subject.BASELINE_SECONDS
        checked += 1
    assert checked == sum(kind == "ask" for kind, *_ in log) == 24


@pytest.mark.parametrize("found,cause,action", [
    ({"state": "problem", "causes": [{"service": "payments-service", "problem": "latency"}],
      "actions": [{"service": "payments-service", "action": "investigate"}]}, False, False),
    ({"state": "problem", "causes": [{"service": "cache-service", "problem": "latency"}],
      "actions": [{"service": "cache-service", "action": "scale_out"}]}, True, False),
    ({"state": "problem", "causes": [],
      "actions": [{"service": "cache-service", "action": "investigate"}]}, False, True)])
def test_victim_is_not_accepted_as_the_cause(found, cause, action):
    assert subject.score(named("slow-cache"), found) == {"cause": cause, "action": action}


@pytest.mark.parametrize("name,found,cause,action", [
    # 증상이 같다고 cache-service를 탓하면 둘 다 틀린다.
    ("slow-query", ANSWERS["slow-cache"], False, False),
    ("slow-query", {"state": "problem", "causes": [{"service": "payments-service", "problem": "latency"}],
                    "actions": [{"service": "payments-service", "action": "scale_out"}]}, True, False),
    ("two-faults", ANSWERS["memory-leak"], False, False),
    ("memory-leak", ANSWERS["two-faults"], False, False),
    ("cpu-spike", ANSWERS["normal"], False, True),
    ("cpu-spike", ANSWERS["cpu-overload"], False, False),
    ("normal", ANSWERS["cpu-spike"], False, True),
    ("normal", {"state": "unclear", "causes": [], "actions": []}, False, True),
    ("cache-down", {"state": "problem", "causes": [{"service": "payments-service", "problem": "errors"}],
                    "actions": [{"service": "payments-service", "action": "investigate"}]}, False, False)])
def test_partly_right_answers_are_not_accepted(name, found, cause, action):
    assert subject.score(named(name), found) == {"cause": cause, "action": action}


def test_spike_is_over_but_still_in_the_history_when_asked(world):
    subject.run(1, 10, [], (named("cpu-spike"),))
    times = {kind: at for kind, _, at in world["log"]}
    # 끈 뒤 30초 평균까지 내려왔고, 5분 전 값은 장애 중이다.
    assert times["ask"] - times["stop"] > 60
    assert times["start"] + 45 <= times["ask"] - 300 <= times["stop"] - 15


def test_group_limits_the_plan(capsys):
    assert subject.main(["--group", "new", "--repeats", "3"]) == 0
    assert "상황 4가지 × 3회 = 12건, 약 78분" in capsys.readouterr().out
    assert subject.main(["--only", "cache-down,cpu-spike"]) == 0
    assert "상황 2가지 × 1회" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        subject.main(["--only", "typo"])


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
    monkeypatch.setattr(subject, "check_models", lambda: None)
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


def test_bad_key_is_reported_before_any_fault_starts(world, monkeypatch):
    monkeypatch.setattr(subject, "check_ready", lambda: None)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **kw: None)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")

    def refuse(text):
        raise ConnectionError("server.py가 답하지 못했습니다: API 키를 확인하세요")
    monkeypatch.setattr(subject, "ask_agent", refuse)
    with pytest.raises(SystemExit, match="API 키"):
        subject.main(["--run"])
    assert world["log"] == []


@pytest.mark.parametrize("body,shown", [(b'{"detail": "API \xed\x82\xa4"}', "API 키"), (b"oops", "503")])
def test_reason_given_by_the_server_is_shown(monkeypatch, body, shown):
    import io

    def refuse(*args, **kwargs):
        raise subject.urllib.error.HTTPError("http://x", 503, "Service Unavailable", {}, io.BytesIO(body))
    monkeypatch.setattr(fault.urllib.request, "urlopen", refuse)
    with pytest.raises(ConnectionError, match=shown):
        subject.ask_agent("q")
