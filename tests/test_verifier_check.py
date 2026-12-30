"""검증 시험의 문항·채점·중단 조건을 외부 호출 없이 검사한다."""
import asyncio
import json

import httpx
import pytest

from agent.claude_llm import ClaudeLLM
from agent.validation import CRITERIA, AnswerValidator
from evaluation import verifier_check
from evaluation.verifier_check import blocked_by_rules, load_cases, render, run_cases, summarize
from test_claude_backend import message


def review_json(failed=None):
    return json.dumps({"checks": [
        {"criterion": name, "status": "pass", "evidence_ids": []} if name != failed else
        {"criterion": name, "status": "fail", "evidence_ids": [], "quote": "",
         "reason": "근거와 다릅니다", "correction": "고치세요"} for name in CRITERIA]}, ensure_ascii=False)


class Reviewer:
    """초안을 받아 어떤 기준을 반려할지 정하는 검증 모델 대역."""
    name = "stub"

    def __init__(self, decide):
        self.decide, self.calls = decide, 0

    async def review(self, query, draft, collected, targets):
        self.calls += 1
        return review_json(self.decide(draft)), {}


def check(model, cases, **options):
    return asyncio.run(run_cases(AnswerValidator(model), cases, **options))


@pytest.fixture
def cases():
    return load_cases()


def pick(cases, *names):
    return [case for case in cases if case["id"] in names]


def test_cases_are_distinct_and_labelled(cases):
    assert len({case["id"] for case in cases}) == len({case["draft"] for case in cases}) == len(cases)
    assert all(set(case["expected"]) <= set(CRITERIA) for case in cases)
    assert {bool(case["expected"]) for case in cases} == {True, False}


def test_rules_accept_every_correct_answer(cases):
    assert [case["id"] for case in cases if not case["expected"] and blocked_by_rules(case)] == []


def test_most_errors_reach_the_model(cases):
    """규칙이 다 막으면 모델 검증을 시험할 수 없다."""
    wrong = [case for case in cases if case["expected"]]
    assert sum(not blocked_by_rules(case) for case in wrong) >= 20


def test_an_edit_that_no_longer_matches_is_reported(tmp_path):
    fixture = json.loads(verifier_check.FIXTURE.read_text(encoding="utf-8"))
    fixture["cases"][0]["edits"] = [["기준 답변에 없는 문장", "x"]]
    changed = tmp_path / "f.json"
    changed.write_text(json.dumps(fixture), encoding="utf-8")
    with pytest.raises(ValueError, match="정확히 한 번"):
        load_cases(changed)


def test_model_that_accepts_everything_scores_zero(cases):
    model = Reviewer(lambda draft: None)
    records, stopped = check(model, cases)
    total = summarize(records)
    assert stopped is None and total["false_reject"] == 0
    assert total["model_caught"] == 0 and total["reached_model"] > 0
    assert total["caught"] == total["wrong"] - total["reached_model"]
    assert model.calls == total["reached_model"] + total["clean"]


def test_model_that_rejects_everything_is_not_rewarded(cases):
    total = summarize(check(Reviewer(lambda draft: "coverage"), cases)[0])
    assert total["caught"] == total["wrong"] and total["false_reject"] == total["clean"]
    assert total["right_reason"] < total["caught"]


def test_unfinished_review_is_neither_caught_nor_missed(cases):
    class Broken:
        async def review(self, *args):
            raise httpx.ConnectError("offline")
    records, stopped = check(Broken(), cases)
    total = summarize(records)
    assert len(records) == 3 and "3번" in stopped
    assert (total["errors"], total["wrong"], total["clean"]) == (3, 0, 0)
    assert "ConnectError" in render(records)


def test_report_lists_missed_and_wrong_reason_cases(cases):
    chosen = pick(cases, "ok-cache-1", "time-period", "ground-executed")
    records, _ = check(Reviewer(lambda draft: None if "12시간" in draft else "coverage"), chosen)
    report = render(records)
    assert "| 틀린 답변을 막은 비율 | 1/2 (50%) |" in report
    assert "| time-period | 놓침 |" in report and "| ok-cache-1 | 잘못 반려 |" in report
    assert "| ground-executed | 모델이 막음 (다른 이유) |" in report


@pytest.fixture
def claude(monkeypatch):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json=message(review_json()))
    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(respond), **kw))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline")
    return requests


def test_spending_stops_at_the_limit(cases, claude):
    chosen = pick(cases, "ok-cache-1", "ok-cache-2", "ok-compare")
    model = ClaudeLLM("claude-sonnet-5-6", 0)
    records, stopped = check(model, chosen, max_usd=1e-9)
    assert len(records) == len(claude) == 1 and records[0]["usd"] > 0 and "한도" in stopped


def test_nothing_is_called_without_run(monkeypatch, capsys):
    monkeypatch.setattr("agent.model_factory.build_answer_validator", lambda *a: pytest.fail("모델을 만들면 안 된다"))
    assert verifier_check.main([]) == 0
    assert "모델을 호출하지 않았습니다" in capsys.readouterr().out


def test_run_saves_the_result(tmp_path, monkeypatch, capsys, claude):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **kw: None)
    monkeypatch.setenv("LLM_BACKEND", "claude")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    cases = load_cases()
    monkeypatch.setattr(verifier_check, "load_cases", lambda: cases)
    monkeypatch.setattr(verifier_check, "ROOT", tmp_path)
    assert verifier_check.main(["--run", "--only", "ok-cache-1,num-digits,time-period"]) == 0
    [saved] = (tmp_path / "evaluation/results").glob("verifier-check-*.json")
    result = json.loads(saved.read_text(encoding="utf-8"))
    assert {r["id"]: r["verdict"] for r in result["records"]} == {
        "ok-cache-1": "passed", "num-digits": "rule", "time-period": "missed"}
    assert len(claude) == 2 and result["summary"]["usd"] > 0
    assert "놓침" in capsys.readouterr().out


def test_stub_backend_is_refused(monkeypatch):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **kw: None)
    monkeypatch.setenv("LLM_BACKEND", "fake")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    with pytest.raises(SystemExit, match="실제 모델"):
        verifier_check.main(["--run"])
