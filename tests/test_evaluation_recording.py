import asyncio
import gzip
import json

import httpx
import pytest

from evaluation.recording_server import UsageRecorder, instrument_handler


def test_sync_and_async_provider_usage_are_separated_from_request_content(tmp_path, monkeypatch):
    recorder = UsageRecorder(tmp_path)
    token = recorder.current.set({"case_id": "C01", "turn": 1, "repetition": 1})
    try:
        body = {"model": "gpt-4o-2024", "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}
        response = httpx.Response(200, json=body)
        def post(url, **kwargs):
            return response
        wrapped = recorder.wrap_sync(post)
        assert wrapped("https://api.openai.com/v1/chat/completions", json={"model": "gpt-4o"}, headers={"Authorization": "secret"}) is response
        async def apost():
            transport = httpx.MockTransport(lambda request: httpx.Response(
                200, json={"model": "qwen3:8b", "prompt_eval_count": 20, "eval_count": 3}))
            async with httpx.AsyncClient(transport=transport) as client:
                await client.post("http://localhost:11434/api/chat", json={"model": "qwen3:8b"},
                                  headers={"Authorization": "secret"})
        monkeypatch.setattr(httpx.AsyncClient, "send", recorder.wrap_send(httpx.AsyncClient.send))
        asyncio.run(apost())
    finally:
        recorder.current.reset(token)
    text = (tmp_path / "model-usage.jsonl").read_text()
    rows = [json.loads(s) for s in text.splitlines()]
    assert [r["usage"]["total_tokens"] for r in rows] == [12, 23]
    assert [r["provider"] for r in rows] == ["openai", "ollama"]
    assert "secret" not in text and "Authorization" not in text


def test_network_failure_is_recorded_without_fabricated_zero_tokens(tmp_path):
    recorder = UsageRecorder(tmp_path)
    token = recorder.current.set({"case_id": "C01", "turn": 1, "repetition": 1})
    def fail(url, **kwargs):
        raise httpx.ConnectError("secret details")
    try:
        with pytest.raises(httpx.ConnectError):
            recorder.wrap_sync(fail)("https://api.openai.com/v1/chat/completions", json={"model": "gpt-4o"})
    finally:
        recorder.current.reset(token)
    row = json.loads((tmp_path / "model-usage.jsonl").read_text())
    assert row["usage"] is None
    assert row["error"] == "ConnectError"
    assert "secret" not in str(row)


def test_unrelated_http_and_index_startup_are_not_model_calls(tmp_path):
    recorder = UsageRecorder(tmp_path)
    recorder.wrap_sync(lambda *a, **kw: httpx.Response(200))("https://api.openai.com/v1/chat/completions")
    token = recorder.current.set({"case_id": "C01", "turn": 1, "repetition": 1})
    try:
        recorder.wrap_sync(lambda *a, **kw: httpx.Response(200))("https://example.com")
    finally:
        recorder.current.reset(token)
    assert not (tmp_path / "model-usage.jsonl").exists()


def test_recorded_handler_preserves_response_and_records_failure_state(tmp_path):
    recorder = UsageRecorder(tmp_path)
    plan = [{"case_id": "C01", "turn": 1, "repetition": 1, "thread_id": "s", "message": "question"}]
    async def original(app, message, thread_id, **kwargs):
        assert recorder.current.get()["case_id"] == "C01"
        raise RuntimeError("internal")
    handler = instrument_handler(original, recorder, plan, {"run_id": "r", "dataset_sha256": "h"})
    with pytest.raises(RuntimeError):
        asyncio.run(handler(None, "question", "s"))
    row = json.loads((tmp_path / "evidence.jsonl").read_text())
    assert row["error"] == "RuntimeError"
    assert recorder.current.get() is None


def test_real_http_app_records_state_and_trace_without_external_provider(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from langsmith import Client, tracing_context
    import server
    from test_app_runtime import make_test_app
    app, _, _ = make_test_app()
    recorder = UsageRecorder(tmp_path)
    plan = [{"case_id": "C07", "turn": 1, "repetition": 1, "thread_id": "recorded", "message": "안녕"}]
    monkeypatch.setattr(server, "_handle_chat", instrument_handler(server._handle_chat, recorder, plan,
                                                                 {"run_id": "offline", "dataset_sha256": "h"}))
    monkeypatch.setattr(Client, "create_run", lambda *a, **kw: None)
    monkeypatch.setattr(Client, "update_run", lambda *a, **kw: None)
    trace_client = Client(api_url="http://127.0.0.1:1", api_key="offline-test-key",
                          auto_batch_tracing=False, info={"version": "0"})
    try:
        with tracing_context(enabled="local", client=trace_client):
            with TestClient(app) as client:
                result = client.post('/chat', json={"message": "안녕", "thread_id": "recorded"})
    finally:
        trace_client.close()
    assert result.status_code == 200
    row = json.loads((tmp_path / "evidence.jsonl").read_text())
    assert row["state"]["final"] == result.json()["reply"]
    assert row["source_run_id"] == result.json()["metadata"]["langsmith_run_id"]
    assert row["trace_elapsed_ms"] > 0


OPENAI_STREAM = (b'data: {"model":"gpt-4o-2024","choices":[{"delta":{"content":"\xeb\x8b\xb5"}}]}\n\n'
                 b'data: {"model":"gpt-4o-2024","choices":[],"usage":'
                 b'{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}\n\ndata: [DONE]\n\n')
OLLAMA_STREAM = (b'{"model":"qwen3:8b","message":{"content":"\xeb\x8b\xb5"},"done":false}\n'
                 b'{"model":"qwen3:8b","message":{"content":""},"done":true,"prompt_eval_count":10,"eval_count":2}\n')


def write_answers(tmp_path, monkeypatch, backend, responses, *, on_token=lambda piece: None):
    """실제 작성 모델 코드를 계측기 아래에서 실행하고 (답변 또는 예외, 기록)을 돌려준다."""
    from agent import llm_http
    from agent.ollama_llm import OllamaQualityLLM
    from agent.openai_llm import OpenAIQualityLLM
    recorder, original = UsageRecorder(tmp_path), httpx.AsyncClient
    monkeypatch.setattr(original, "send", recorder.wrap_send(original.send))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original(
        transport=httpx.MockTransport(lambda request: responses.pop(0)), **kwargs))
    model = (OpenAIQualityLLM if backend == "openai" else OllamaQualityLLM)("writer", 0.005)

    async def exercise():
        recorder.current.set({"case_id": "C01", "turn": 1, "repetition": 1})
        try:
            return (await model.write("질문", [], 1, None, on_token=on_token))[0]
        except (httpx.HTTPError, RuntimeError) as error:
            return error
        finally:
            await llm_http.close_shared_client()

    result = asyncio.run(exercise())
    return result, [json.loads(line) for line in (tmp_path / "model-usage.jsonl").read_text().splitlines()]


def stream_of(content, status=200, **headers):
    """실제 네트워크처럼 줄 중간에서 끊긴 조각으로 본문을 보낸다."""
    async def chunks():
        for start in range(0, len(content), 7):
            yield content[start:start + 7]
    return httpx.Response(status, headers={"content-type": "text/event-stream", **headers}, content=chunks())


@pytest.mark.parametrize("backend,content,model", [
    ("openai", OPENAI_STREAM, "gpt-4o-2024"), ("ollama", OLLAMA_STREAM, "qwen3:8b")])
@pytest.mark.parametrize("compressed", [False, True])
def test_streamed_answer_usage_is_recorded_once(tmp_path, monkeypatch, backend, content, model, compressed):
    response = stream_of(gzip.compress(content), **{"content-encoding": "gzip"}) if compressed else stream_of(content)
    answer, rows = write_answers(tmp_path, monkeypatch, backend, [response])
    assert answer == "답"
    assert len(rows) == 1
    assert rows[0]["usage"]["total_tokens"] == 12
    assert (rows[0]["provider"], rows[0]["requested_model"], rows[0]["resolved_model"]) == (backend, "writer", model)
    assert rows[0]["elapsed_ms"] > 0 and rows[0]["case_id"] == "C01" and "error" not in rows[0]


def test_retried_stream_records_each_attempt(tmp_path, monkeypatch):
    answer, rows = write_answers(tmp_path, monkeypatch, "openai", [
        stream_of(b"{}", 503, **{"retry-after": "0"}), stream_of(OPENAI_STREAM)])
    assert answer == "답"
    assert [(r["http_status"], (r["usage"] or {}).get("total_tokens")) for r in rows] == [(503, None), (200, 12)]


def failing_receiver(piece):
    raise RuntimeError("화면 전달 실패")


@pytest.mark.parametrize("on_token,error", [
    (lambda piece: None, httpx.RemoteProtocolError), (failing_receiver, RuntimeError)])
def test_interrupted_stream_does_not_fabricate_usage(tmp_path, monkeypatch, on_token, error):
    first_token_only = OPENAI_STREAM.split(b"\n\n")[0] + b"\n\n"
    result, rows = write_answers(tmp_path, monkeypatch, "openai", [stream_of(first_token_only)], on_token=on_token)
    assert isinstance(result, error)
    assert [(r["http_status"], r["usage"]) for r in rows] == [(200, None)]
