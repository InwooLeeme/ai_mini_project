"""OpenAI 답변의 토큰 중계, 연결 재사용, 중단 처리를 외부 호출 없이 검사한다."""
import asyncio
import json

import anyio
import httpx
import pytest

import server
from agent import llm_http
from agent.openai_llm import OpenAIFastLLM, OpenAIQualityLLM
from test_app_runtime import make_test_app

USAGE = {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}


def sse(*chunks, done=True):
    frames = [f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n" for chunk in chunks]
    return "".join(frames + ["data: [DONE]\n\n"] * done).encode()


def delta(text):
    return {"model": "resolved", "choices": [{"index": 0, "delta": {"content": text}}]}


def respond_with(monkeypatch, handler):
    """생성된 클라이언트 목록을 함께 돌려줘 연결 재사용을 확인할 수 있게 한다."""
    original, created = httpx.AsyncClient, []

    def build(**kwargs):
        created.append(original(transport=httpx.MockTransport(handler), **kwargs))
        return created[-1]
    monkeypatch.setattr(httpx, "AsyncClient", build)
    return created


def stream_response(body):
    return httpx.Response(200, headers={"content-type": "text/event-stream; charset=utf-8"}, content=body)


@pytest.mark.parametrize("model,method,args", [
    (OpenAIQualityLLM, "write", ("CPU", [], 1, None)), (OpenAIFastLLM, "chat", ("안녕", []))])
def test_answer_is_relayed_piece_by_piece_with_usage(monkeypatch, model, method, args):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        # U+2028은 JSON 문자열 안에 그대로 올 수 있으며 줄 경계가 아니다.
        return stream_response(sse(delta("CPU\u2028"), delta("91%"),
                                   {"model": "resolved", "choices": [], "usage": USAGE}))
    respond_with(monkeypatch, handler)
    pieces = []
    content, usage = asyncio.run(getattr(model("m", 1.0), method)(*args, on_token=pieces.append))
    assert pieces == ["CPU\u2028", "91%"]
    assert content == "CPU\u202891%"
    assert usage["tokens"] == 13 and usage["prompt"].startswith("[SYSTEM]")
    assert requests[0]["stream"] is True
    assert requests[0]["stream_options"] == {"include_usage": True}


def test_call_without_token_receiver_is_not_streamed(monkeypatch):
    def handler(request):
        assert "stream" not in json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "완성"}}], "usage": USAGE})
    respond_with(monkeypatch, handler)
    assert asyncio.run(OpenAIQualityLLM("m", 0).write("CPU", [], 1, None))[0] == "완성"


@pytest.mark.parametrize("body", [
    sse(delta("절반만"), done=False), sse(delta("절반만"), {"error": {"message": "secret"}})])
def test_interrupted_answer_is_an_error_not_a_complete_draft(monkeypatch, body):
    respond_with(monkeypatch, lambda request: stream_response(body))
    with pytest.raises(httpx.RemoteProtocolError) as error:
        asyncio.run(OpenAIQualityLLM("m", 0).write("CPU", [], 1, None, on_token=lambda piece: None))
    assert "secret" not in str(error.value)


def test_stream_is_retried_before_the_first_token(monkeypatch):
    responses = [httpx.Response(503, headers={"retry-after": "0"}), stream_response(sse(delta("답")))]
    respond_with(monkeypatch, lambda request: responses.pop(0))
    pieces = []
    asyncio.run(OpenAIQualityLLM("m", 0).write("CPU", [], 1, None, on_token=pieces.append))
    assert pieces == ["답"]


def test_rejected_stream_reports_the_status(monkeypatch):
    respond_with(monkeypatch, lambda request: httpx.Response(401, json={"error": {"code": "bad"}}))
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(OpenAIQualityLLM("m", 0).write("CPU", [], 1, None, on_token=lambda piece: None))


def test_models_share_one_client_until_it_is_closed(monkeypatch):
    created = respond_with(monkeypatch, lambda request: httpx.Response(
        200, json={"choices": [{"message": {"content": '{"route": "chat"}'}}]}))

    async def exercise():
        await OpenAIFastLLM("fast", 0).route("CPU")
        await OpenAIQualityLLM("quality", 0).write("CPU", [], 1, None)
        assert len(created) == 1
        await llm_http.close_shared_client()
        assert created[0].is_closed
        await OpenAIFastLLM("fast", 0).route("CPU")
        assert len(created) == 2
        await llm_http.close_shared_client()
    asyncio.run(exercise())


@pytest.mark.parametrize("finished", [False, True])
def test_disconnect_keeps_the_question_once(finished):
    """중단한 질문은 남기고, 이미 저장한 답변은 중복 기록하지 않는다."""
    app, store, _ = make_test_app()
    model_calls = []

    async def exercise():
        async with app.router.lifespan_context(app):
            if not finished:
                async def endless(*args, **kwargs):
                    model_calls.append("시작")
                    try:
                        await asyncio.Event().wait()
                    finally:
                        model_calls.append("취소")
                app.state.deps.quality_llm.write = endless
            request = type("Request", (), {"app": app})()
            response = await server.chat_stream(request, "web-01 장애 진단", "t")

            async def consume():
                async for frame in response.body_iterator:
                    if finished and "FinalAnswer" in frame:
                        await asyncio.Event().wait()
            # Starlette가 접속 종료 시 쓰는 것과 같은 anyio 취소로 검사한다.
            async with anyio.create_task_group() as group:
                group.start_soon(consume)
                await anyio.sleep(0.3)
                group.cancel_scope.cancel()
            await asyncio.sleep(0.05)
            assert model_calls == ([] if finished else ["시작", "취소"])
            await response.body_iterator.aclose()
            messages = store.load("t")
        assert [m["role"] for m in messages] == ["user", "assistant"]
        assert (messages[1]["content"] == "답변 생성을 중단했습니다.") is not finished
    asyncio.run(exercise())
