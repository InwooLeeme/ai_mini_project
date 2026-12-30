"""요청별 비용·시간·반려 사유의 기록과 리포트를 외부 호출 없이 검사한다."""
import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

import server
from agent.claude_llm import ClaudeQualityLLM
from agent.run_metrics import call_cost, start_run, prompt_version
from agent.session_store import SqliteSessionStore
from evaluation.run_report import load_runs, render
from test_app_runtime import decode_sse, make_test_app
from test_claude_backend import events, message, sse
from test_llm_call_budget import DRAFT, review


@pytest.mark.parametrize("model,usage,expected", [
    ("claude-sonnet-5-6", {"input_tokens": 1000, "output_tokens": 2000}, 0.022),
    ("claude-haiku-5-5", {"input_tokens": 1000, "output_tokens": 0, "cache_read_input_tokens": 1000}, 0.00011),
    ("unknown", {"input_tokens": 1, "output_tokens": 1}, None),
    ("claude-sonnet-5-6", {"input_tokens": 1000}, None),
    ("claude-haiku-5-5", {"input_tokens": 100_001, "output_tokens": 1}, None)])
def test_cost_is_never_guessed(model, usage, expected):
    assert call_cost(model, usage) == (None if expected is None else pytest.approx(expected))


@pytest.mark.parametrize("response,status,priced", [
    (lambda: sse(events("답")), "ok", True),
    (lambda: sse(events("답", stop_reason="max_tokens")), "failed", True),
    (lambda: sse(events("답", done=False)), "failed", False)])
def test_cut_off_answer_is_priced_but_broken_stream_is_not(monkeypatch, response, status, priced):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline")
    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
        transport=httpx.MockTransport(lambda request: response()), **kw))
    metrics = start_run()
    try:
        asyncio.run(ClaudeQualityLLM("claude-sonnet-5-6", 0).write("q", [], 1, None, on_token=lambda p: None))
    except (ValueError, httpx.HTTPError):
        pass
    [call] = metrics.record()["calls"]
    assert (call["stage"], call["status"], call["usd"] is not None) == ("작성", status, priced)
    assert call["first_token_ms"] is not None


def ask(app, client, transport, thread="t"):
    question = {"message": "web-01 장애 진단", "thread_id": thread}
    if transport == "http":
        return client.post("/chat", json=question)
    return decode_sse(client.get("/chat/stream", params=question))


@pytest.mark.parametrize("transport", ["http", "sse"])
@pytest.mark.parametrize("outcome", ["passed", "limited", "failed"])
def test_every_request_is_recorded_once_with_rejections(transport, outcome):
    app, store, _ = make_test_app()
    replies = {"passed": [review("coverage"), review()], "limited": [review("coverage")] * 2, "failed": []}[outcome]

    async def write(*args, **kwargs):
        if outcome == "failed":
            raise KeyError("secret")
        return DRAFT, {"usd": 0}

    async def check(*args):
        return replies.pop(0), {"usd": 0}
    with TestClient(app) as client:
        app.state.deps.quality_llm.write, app.state.deps.quality_llm.review = write, check
        ask(app, client, transport)
        rows = store.conn.execute("SELECT status, prompt_version, metrics FROM runs").fetchall()
    assert [(status, version) for status, version, _ in rows] == [(outcome, prompt_version())]
    record = json.loads(rows[0][2])
    assert [r["code"] for r in record["rejections"]] == ["coverage"] * {"passed": 1, "limited": 2, "failed": 0}[outcome]
    assert "secret" not in rows[0][2]


def test_concurrent_requests_do_not_mix_records():
    from agent.run_metrics import track_call

    async def request(stage):
        metrics = start_run()
        for _ in range(3):
            with track_call(stage, "m"):
                await asyncio.sleep(0)
        return [call.stage for call in metrics.calls]

    async def exercise():
        return await asyncio.gather(*(asyncio.create_task(request(name)) for name in "ab"))
    assert asyncio.run(exercise()) == [["a"] * 3, ["b"] * 3]


def run_record(status, usd, version="v1", rejections=(), unpriced=0):
    calls = [{"stage": "작성", "model": "m", "status": "ok", "elapsed_ms": 8000, "first_token_ms": 2000,
              "usd": usd, "input_tokens": 1000, "output_tokens": 900}]
    return version, status, {"elapsed_ms": 14000, "usd": usd, "unpriced_calls": unpriced, "calls": calls,
                             "rejections": [{"attempt": 1, "code": c, "quote": "", "reason": "누락"} for c in rejections]}


def test_report_compares_versions_and_counts_failed_cost(tmp_path):
    path = tmp_path / "s.db"
    store = SqliteSessionStore(path)
    for version, status, metrics in [
            run_record("passed", 0.03), run_record("limited", 0.05, rejections=["coverage"]),
            run_record("passed", 0.02, "v2"), run_record("cancelled", None, "v2", unpriced=1)]:
        store.record_run("t", "CPU | 급증", status, version, metrics)
    store.close()
    report = render(load_runs(path))
    # v1은 통과 1건을 얻는 데 0.08달러를 썼다.
    assert "| v1 | 2 | 1/2 | 14.0초 | $0.0400 | $0.0800 | 900 |" in report
    assert "| v2 | 1 | 1/1 | 14.0초 | $0.0200 | $0.0200 | 900 |" in report
    assert "| coverage | 1 | 누락 |" in report and "중단" in report and "CPU / 급증" in report
    assert len(load_runs(path, limit=1)) == 1


def test_report_explains_a_missing_or_old_database(tmp_path):
    import sqlite3
    with pytest.raises(SystemExit, match="기록이 없습니다"):
        load_runs(tmp_path / "none.db")
    sqlite3.connect(tmp_path / "old.db").close()
    with pytest.raises(SystemExit, match="다시 켜고"):
        load_runs(tmp_path / "old.db")


def test_cancelled_request_is_recorded(monkeypatch):
    import anyio
    app, store, _ = make_test_app()

    async def exercise():
        async with app.router.lifespan_context(app):
            async def endless(*args, **kwargs):
                await asyncio.Event().wait()
            app.state.deps.quality_llm.write = endless
            response = await server.chat_stream(type("Request", (), {"app": app})(), "web-01 장애 진단", "t")

            async def consume():
                async for _ in response.body_iterator:
                    pass
            async with anyio.create_task_group() as group:
                group.start_soon(consume)
                await anyio.sleep(0.3)
                group.cancel_scope.cancel()
            return store.conn.execute("SELECT status FROM runs").fetchall()
    assert asyncio.run(exercise()) == [("cancelled",)]


def test_message_helper_matches_priced_shape():
    assert call_cost("claude-sonnet-5-6", message("x")["usage"]) == pytest.approx((90 * 2 + 20 * 10 + 10 * 0.1) / 1e6)
