"""모델·검색 장애에서 재시도, 안내, 이력 보존과 서버 응답성을 확인한다."""
import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

import web_demo_server
from agent import llm_http, runtime
from agent.llm_http import MissingAPIKeyError
from agent.ollama_llm import OllamaFastLLM
from agent.openai_llm import OpenAIFastLLM, OpenAIQualityLLM
from test_app_runtime import StubMCP, decode_sse, make_test_app


def mock_transport(monkeypatch, handler):
    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
        transport=httpx.MockTransport(handler), **kw))


def call(responses, **kwargs):
    """준비한 응답·예외를 차례로 돌려주고 최종 응답과 호출 횟수를 반환한다."""
    calls = []

    def handler(request):
        calls.append(request)
        item = responses[len(calls) - 1]
        if isinstance(item, Exception):
            raise item
        return item

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await llm_http.post_with_retry(client, "http://model/x", base_delay=0, **kwargs)
    return calls, lambda: asyncio.run(exercise())


@pytest.mark.parametrize("first", [
    httpx.Response(429), httpx.Response(503, headers={"retry-after": "0"}), httpx.ConnectError("down")])
def test_transient_failure_is_retried(first):
    calls, run = call([first, httpx.Response(200)])
    assert run().status_code == 200
    assert len(calls) == 2


@pytest.mark.parametrize("response", [
    httpx.Response(401), httpx.Response(429, headers={"retry-after": "60"}),
    httpx.Response(429, json={"error": {"code": "insufficient_quota"}})])
def test_hopeless_response_is_returned_without_retry(response):
    calls, run = call([response])
    assert run().status_code == response.status_code
    assert len(calls) == 1


def test_retries_stop_and_timeouts_are_not_repeated():
    calls, run = call([httpx.Response(500)] * 3)
    assert run().status_code == 500
    assert len(calls) == 3
    calls, run = call([httpx.ConnectError("down")] * 3)
    with pytest.raises(httpx.ConnectError):
        run()
    assert len(calls) == 3
    calls, run = call([httpx.ReadTimeout("slow")])
    with pytest.raises(httpx.ReadTimeout):
        run()
    assert len(calls) == 1


@pytest.mark.parametrize("model,method,args", [
    (OpenAIFastLLM, "route", ("CPU",)),
    (OpenAIFastLLM, "chat", ("안녕", [])), (OpenAIQualityLLM, "write", ("CPU", [], 1, None)),
    (OllamaFastLLM, "route", ("CPU",))])
def test_model_calls_do_not_block_the_event_loop(monkeypatch, model, method, args):
    async def exercise():
        entered, release = asyncio.Event(), asyncio.Event()

        async def respond(request):
            entered.set()
            await release.wait()
            message = {"content": '{"route": "chat"}'}
            return httpx.Response(200, json={"message": message, "choices": [{"message": message}]})

        mock_transport(monkeypatch, respond)
        task = asyncio.create_task(getattr(model("m", 0), method)(*args))
        await asyncio.wait_for(entered.wait(), 1)
        assert not task.done()  # 응답 대기 중에도 다른 코루틴이 실행된다.
        release.set()
        await asyncio.wait_for(task, 1)

    asyncio.run(exercise())


@pytest.mark.parametrize("error,status", [
    (httpx.ConnectError("secret-host"), 503), (KeyError("secret"), 500), (MissingAPIKeyError("secret"), 503)])
def test_failed_request_is_explained_and_kept_in_history(error, status):
    app, store, _ = make_test_app()

    async def broken(*args, **kwargs):
        raise error

    with TestClient(app) as client:
        app.state.deps.quality_llm.write = broken
        request = {"message": "web-01 장애 진단", "thread_id": "http"}
        response = client.post("/chat", json=request)
        assert response.status_code == status
        assert "secret" not in response.text
        events = decode_sse(client.get("/chat/stream", params={**request, "thread_id": "sse"}))
        assert events[-1] == {"type": "Error", "message": response.json()["detail"]}
        for thread in ("http", "sse"):
            assert store.load(thread) == [
                {"role": "user", "content": "web-01 장애 진단"},
                {"role": "assistant", "content": response.json()["detail"]}]
        assert client.get("/health").status_code == 200


def test_runbook_search_failure_still_reports_observations():
    class Broken:
        async def search(self, query, observations):
            raise httpx.ConnectError("down")

    app, _, _ = make_test_app()
    with TestClient(app) as client:
        app.state.deps.runbook_retriever = Broken()
        events = decode_sse(client.get("/chat/stream", params={"message": "web-01 장애 진단"}))
        assert next(e for e in events if e["type"] == "RunbookSearchFailed")["error_type"] == "ConnectError"
        reply = events[-1]["reply"]
        assert "런북 검색에 실패" in reply and "CPU 34.0%" in reply
        assert "찾지 못했습니다" not in reply  # 근거가 없다는 결과로 오해시키지 않는다.


def test_cross_site_browser_requests_are_rejected():
    app, store, _ = make_test_app()
    headers = {"sec-fetch-site": "cross-site"}
    with TestClient(app) as client:
        assert client.get("/chat/stream", params={"message": "안녕"}, headers=headers).status_code == 403
        assert client.post("/chat", json={"message": "안녕"}, headers=headers).status_code == 403
        assert store.load("default") == []
        assert client.post("/chat", json={"message": "안녕"},
                           headers={"sec-fetch-site": "same-origin"}).status_code == 200
    proxy = TestClient(web_demo_server.app)
    assert proxy.get("/chat/stream", params={"message": "안녕"}, headers=headers).status_code == 403
    assert proxy.post("/chat", content=json.dumps({"message": "안녕"}), headers=headers).status_code == 403


def test_web_screen_is_local_only_by_default():
    assert web_demo_server.HOST == "127.0.0.1"


@pytest.mark.parametrize("llm,rag,indexed", [
    (None, None, False), ("fake", "", False), ("fake", "openai", True), ("ollama", None, True)])
def test_fake_backend_starts_without_rag_service(monkeypatch, llm, rag, indexed):
    for name, value in (("LLM_BACKEND", llm), ("RAG_BACKEND", rag)):
        monkeypatch.delenv(name, raising=False) if value is None else monkeypatch.setenv(name, value)

    async def build(mcp):
        return "retriever"

    monkeypatch.setattr(runtime, "build_retriever", build)
    assert asyncio.run(runtime.default_retriever(StubMCP())) == ("retriever" if indexed else None)


@pytest.mark.parametrize("status,expected", [(401, "API 키"), (403, "API 키"), (429, "연결하지 못해")])
def test_rejected_api_key_is_explained(status, expected):
    app, store, _ = make_test_app()

    async def route(query):
        request = httpx.Request("POST", "https://model.test")
        raise httpx.HTTPStatusError("거절", request=request, response=httpx.Response(status, request=request))
    with TestClient(app) as client:
        app.state.deps.fast_llm.route = route
        response = client.post("/chat", json={"message": "web-01 장애 진단"})
        assert response.status_code == 503 and expected in response.json()["detail"]
        assert store.load("default")[-1]["content"] == response.json()["detail"]
