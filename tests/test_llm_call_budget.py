"""결과를 바꾸지 못하는 모델 호출을 하지 않는지 실제 그래프와 검색기로 검사한다."""
import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent import rag
from agent.validation import CRITERIA
from test_app_runtime import decode_sse, make_test_app

QUESTION = {"message": "web-01 장애 진단"}
DRAFT = "1) web-01 CPU 34%입니다. 2) 추가 로그와 발생 시각을 확인해 주세요."


def review(*failed):
    return json.dumps({"checks": [
        {"criterion": c, "status": "fail", "evidence_ids": [0], "quote": "", "reason": f"{c} 문제",
         "correction": "고치세요."} if c in failed else
        {"criterion": c, "status": "pass", "evidence_ids": [0], "quote": "", "reason": "NOT_ASSERTED: 없음"}
        for c in CRITERIA]})


def run(reviews=(), retriever=None):
    """작성 모델이 받은 피드백과 검증 호출 수, SSE 이벤트를 돌려준다."""
    app, _, _ = make_test_app()
    feedbacks, reviewed, pending = [], [], list(reviews)

    async def write(query, collected, attempt, feedback, on_token=None):
        feedbacks.append(feedback)
        return f"{DRAFT} ({attempt}차)", {"usd": 0}

    async def check(query, draft, collected, targets):
        reviewed.append(draft)
        return pending.pop(0), {"usd": 0}

    with TestClient(app) as client:
        deps = app.state.deps
        deps.quality_llm.write, deps.quality_llm.review = write, check
        deps.runbook_retriever = retriever
        events = decode_sse(client.get("/chat/stream", params=QUESTION))
    return feedbacks, reviewed, events


class FixedSearch:
    def __init__(self, error=None):
        self.error = error

    async def search(self, query, observations):
        if self.error:
            raise self.error
        return rag.SearchResult([], [], "증상이 구체적이지 않습니다.", {})


@pytest.mark.parametrize("error", [None, RuntimeError("검색 실패")])
def test_fixed_notice_is_not_reviewed(error):
    feedbacks, reviewed, events = run(retriever=FixedSearch(error))
    assert feedbacks == reviewed == []
    assert events[-1]["type"] == "FinalAnswer"
    # 정상인 시스템이라도 검색에 실패했으면 이상 없다고 단정하지 않는다.
    assert events[-1]["validation_status"] == ("limited" if error else "passed")
    assert ("런북" if error else "현재 정상") in events[-1]["reply"]


def test_rewrite_receives_the_previous_draft():
    feedbacks, _, events = run([review("coverage"), review()])
    assert feedbacks[0] is None
    assert "coverage 문제" in feedbacks[1] and f"{DRAFT} (1차)" in feedbacks[1]
    assert events[-1]["validation_status"] == "passed"


@pytest.mark.parametrize("reviews,attempts,status", [
    ([review("coverage"), review("coverage")], 2, "limited"),
    ([review("coverage"), review("coverage", "grounding"), review()], 3, "passed"),
    ([review("coverage", "grounding"), review("coverage"), review()], 3, "passed"),
    ([review("coverage"), review("grounding"), review("coverage")], 3, "limited")])
def test_rewriting_stops_only_when_the_same_issue_repeats(reviews, attempts, status):
    feedbacks, reviewed, events = run(reviews)
    assert len(feedbacks) == len(reviewed) == attempts
    assert events[-1]["validation_status"] == status


HEALTHY = {"system_name": "web-01", "status": "healthy", "alerts": []}
DEGRADED = {"system_name": "log-service", "status": "degraded", "alerts": ["disk usage 95%"]}


@pytest.mark.parametrize("query,observations,called_for", [
    ("web-01 장애 진단", [HEALTHY], []),
    ("web-01 디스크 정리 절차를 알려줘", [HEALTHY], ["web-01"]),
    ("web-01 장애 진단", [HEALTHY | {"alerts": ["CPU high"]}], ["web-01"]),
    ("web-01 장애 진단", [HEALTHY | {"status": "unknown"}], ["web-01"]),
    ("두 서비스 장애 진단", [HEALTHY, DEGRADED], ["log-service"])])
def test_selector_is_called_only_for_systems_that_need_it(query, observations, called_for):
    calls = []

    async def select(query, group, documents):
        calls.append(group[0]["system_name"])
        return ({"answerable": True, "document_ids": ["disk"], "reason": "근거"},
                {"selector_input_tokens": 100, "selector_reason_code": "supported"})

    async def exercise():
        retriever = await rag.RunbookRetriever.create(
            [rag.Document("disk", "runbook://disk", "# Runbook: 디스크 부족\n1. 정리")], None,
            SimpleNamespace(select=select))
        return await retriever.search(query, observations)
    result = asyncio.run(exercise())
    assert calls == called_for
    assert result.usage["selector_call_count"] == len(called_for)
    # 생략한 호출은 미측정이 아니라 0토큰이다.
    assert result.usage["selector_input_tokens"] == 100 * len(called_for)
    assert [d.document_id for d in result.documents] == (["disk"] if called_for else [])
