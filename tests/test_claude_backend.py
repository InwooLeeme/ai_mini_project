"""Claude API의 요청 규격, 사고 블록 처리, 스트리밍과 실패 처리를 외부 호출 없이 검사한다."""
import asyncio
import json
from functools import partial

import httpx
import pytest
from fastapi.testclient import TestClient

import server
from agent import rag, runtime
from agent.claude_llm import ClaudeFastLLM, ClaudeLLM, ClaudeQualityLLM, claude_schema
from agent.session_store import SqliteSessionStore
from agent.validation import REVIEW_SCHEMA
from test_answer_validation import review_reply
from test_app_runtime import StubMCP, decode_sse, make_test_app

THINKING = {"type": "thinking", "thinking": "", "signature": "s"}


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-key")


def message(text, stop_reason="end_turn"):
    return {"type": "message", "model": "resolved", "stop_reason": stop_reason,
            "content": [THINKING, {"type": "text", "text": text}],
            "usage": {"input_tokens": 90, "cache_read_input_tokens": 10, "output_tokens": 20}}


def events(*pieces, stop_reason="end_turn", done=True):
    def text(piece):
        return {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": piece}}
    return [
        {"type": "message_start", "message": {"model": "resolved", "usage": {
            "input_tokens": 90, "cache_read_input_tokens": 10, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": THINKING},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "비공개 사고"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "s"}},
        {"type": "ping"}, *map(text, pieces),
        {"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": {"output_tokens": 20}},
        *[{"type": "message_stop"}] * done]


def sse(items):
    body = "".join(f"event: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n" for e in items)
    return httpx.Response(200, headers={"content-type": "text/event-stream; charset=utf-8"}, content=body.encode())


@pytest.fixture
def respond(monkeypatch):
    """요청을 기록하고 준비한 응답을 돌려준다."""
    original, requests = httpx.AsyncClient, []

    def install(handler):
        def handle(request):
            requests.append(request)
            return handler(json.loads(request.content))
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
            transport=httpx.MockTransport(handle), **kw))
        return requests
    return install


def write(on_token=None):
    return asyncio.run(ClaudeQualityLLM("m", 1.0).write("CPU", [], 1, None, on_token=on_token))


def test_answer_is_streamed_without_thinking_and_usage_is_not_double_counted(respond):
    requests = respond(lambda body: sse(events("CPU ", "91%")))
    pieces = []
    content, usage = write(pieces.append)
    assert pieces == ["CPU ", "91%"] and content == "CPU 91%"
    assert usage["tokens"] == 120 and usage["prompt"].startswith("[SYSTEM]")
    body = json.loads(requests[0].content)
    assert body["stream"] is True and body["output_config"] == {"effort": "medium"}
    assert body["messages"][0]["role"] == "user" and body["system"]
    assert not {"temperature", "top_p", "top_k", "thinking"} & body.keys()
    assert requests[0].headers["x-api-key"] == "offline-key"
    assert requests[0].headers["anthropic-version"] == "2026-10-21"


def test_complete_response_uses_only_text_blocks(respond):
    respond(lambda body: httpx.Response(200, json=message("완성")))
    content, usage = write()
    assert content == "완성" and usage["tokens"] == 120


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal", "schema_enforcement_failed"])
@pytest.mark.parametrize("stream", [False, True])
def test_unfinished_response_is_not_used_as_an_answer(respond, stop_reason, stream):
    respond(lambda body: sse(events("절반", stop_reason=stop_reason)) if stream
            else httpx.Response(200, json=message("절반", stop_reason)))
    with pytest.raises(ValueError, match=stop_reason):
        write((lambda piece: None) if stream else None)


@pytest.mark.parametrize("items", [
    events("절반", done=False),
    events("절반")[:-2] + [{"type": "error", "error": {"type": "overloaded_error", "message": "secret"}}]])
def test_broken_stream_is_a_connection_error(respond, items):
    respond(lambda body: sse(items))
    with pytest.raises(httpx.RemoteProtocolError) as error:
        write(lambda piece: None)
    assert "secret" not in str(error.value)


def test_overload_is_retried_and_rejection_is_reported(respond):
    responses = [httpx.Response(529, headers={"retry-after": "0"}), sse(events("답")), httpx.Response(401)]
    respond(lambda body: responses.pop(0))
    pieces = []
    write(pieces.append)
    assert pieces == ["답"]
    with pytest.raises(httpx.HTTPStatusError):
        write(pieces.append)


def test_missing_key_stops_before_any_request(monkeypatch, respond):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    requests = respond(lambda body: pytest.fail("network call"))
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        write()
    assert requests == []


def test_schema_is_sent_without_rejected_constraints_and_original_is_kept(respond):
    before = json.dumps(REVIEW_SCHEMA)
    requests = respond(lambda body: httpx.Response(200, json=message('{"route":"incident","needs_analysis":false}')))
    result, _ = asyncio.run(ClaudeFastLLM("m", 0).route("CPU 급증"))
    assert result["route"] == "incident"
    asyncio.run(ClaudeLLM("m", 0).review("q", "d", [], []))
    for request in requests:
        config = json.loads(request.content)["output_config"]
        assert config["effort"] == "low" and config["format"]["type"] == "json_schema"
        text = json.dumps(config["format"]["schema"])
        assert not any(key in text for key in ("minItems", "maxItems", "minimum"))
        assert text.count('"type": "object"') == text.count('"additionalProperties": false')
    assert json.dumps(REVIEW_SCHEMA) == before
    # 값 이름이 제약 이름과 같아도 enum은 바꾸지 않는다.
    assert claude_schema({"enum": ["minimum"]}) == {"enum": ["minimum"]}


@pytest.mark.parametrize("override", [None, "custom", ""])
def test_factory_selects_models_per_role(monkeypatch, override):
    from agent.model_factory import build_answer_validator, build_llms
    monkeypatch.setenv("LLM_BACKEND", "claude")
    for role in ("FAST", "QUALITY", "VALIDATOR"):
        monkeypatch.delenv(f"CLAUDE_{role}_MODEL", raising=False)
        if override is not None:
            monkeypatch.setenv(f"CLAUDE_{role}_MODEL", override)
    backend, fast, quality = build_llms()
    validator = build_answer_validator(backend, quality).model
    assert backend == "claude" and validator is not quality
    assert [fast.model, quality.model, validator.model] == (
        ["custom"] * 3 if override else ["claude-haiku-5-5", "claude-sonnet-5-6", "claude-sonnet-5-6"])


def test_diagnosis_streams_and_passes_validation_end_to_end(monkeypatch, respond):
    monkeypatch.setenv("LLM_BACKEND", "claude")
    monkeypatch.setenv("SUPERVISOR_VERSION", "v2")
    draft = "1) web-01 CPU 34%입니다. 2) 추가 로그와 발생 시각을 확인해 주세요."

    def reply(body):
        if body.get("stream"):
            return sse(events(draft[:10], draft[10:]))
        keys = body["output_config"]["format"]["schema"]["properties"]
        return httpx.Response(200, json=message(
            '{"route":"incident","needs_analysis":false}' if "route" in keys
            else review_reply()))
    requests = respond(reply)
    fixture_app, _, _ = make_test_app()
    app = server.create_app(runtime_factory=partial(
        runtime.create_runtime, mcp_factory=StubMCP,
        session_store_factory=lambda: SqliteSessionStore(":memory:"), retriever_factory=None))
    with TestClient(fixture_app), TestClient(app) as client:
        app.state.deps.evidence_collector = fixture_app.state.deps.evidence_collector
        items = decode_sse(client.get("/chat/stream", params={"message": "web-01 장애 진단"}))
        assert client.get("/health").json()["quality_llm"] == "claude:claude-sonnet-5-6"
    assert [e["delta"] for e in items if e["type"] == "AnswerToken"] == [draft[:10], draft[10:]]
    usage = items[-1].pop("usage")
    assert items[-1] == {"type": "FinalAnswer", "reply": draft, "validation_status": "passed"}
    assert usage["model_calls"] == 3 and usage["elapsed_ms"] > 0 and usage["usd"] > 0
    assert len(requests) == 3


def select_reply(document_id):
    return lambda body: httpx.Response(200, json=message(json.dumps(
        {"answerable": True, "document_ids": [document_id], "reason_code": "supported"})))


@pytest.mark.parametrize("extra,expected_candidates", [(0, 2), (300, rag.LEXICAL_CANDIDATES)])
def test_claude_selects_from_a_bounded_candidate_list(monkeypatch, respond, extra, expected_candidates):
    monkeypatch.setenv("LLM_BACKEND", "claude")
    monkeypatch.delenv("RAG_BACKEND", raising=False)
    models = rag.build_models()
    texts = {"disk": "# Runbook: 디스크 용량 부족 대응 절차\n1. 로그를 정리한다.",
             "cert": "# Runbook: 인증서 만료 대응 절차\n1. 갱신한다.",
             **{f"n{i}": f"# Runbook: 정산 {i} 대응 절차\n1. 로그를 확인한다." for i in range(extra)}}
    requests = respond(select_reply("disk"))

    async def exercise():
        retriever = await rag.RunbookRetriever.create(
            [rag.Document(name, f"runbook://{name}", text) for name, text in texts.items()], None, models)
        assert requests == []  # 색인에는 모델을 호출하지 않는다.
        return await retriever.search("log-service 상태 확인", [
            {"system_name": "log-service", "status": "degraded", "alerts": ["disk usage 95%"]}])
    result = asyncio.run(exercise())
    assert [d.document_id for d in result.documents] == ["disk"]
    assert result.usage["selector_total_tokens"] == 120
    body = json.loads(requests[0].content)
    assert body["model"] == "claude-haiku-5-5"
    assert len(json.loads(body["messages"][0]["content"])["candidates"]) == expected_candidates


@pytest.mark.parametrize("llm,configured,expected", [
    ("claude", "ollama", "ollama"), ("openai", "", "ollama"), ("claude", "", "claude")])
def test_explicit_rag_backend_wins(monkeypatch, llm, configured, expected):
    monkeypatch.setenv("LLM_BACKEND", llm)
    monkeypatch.setenv("RAG_BACKEND", configured)
    assert rag.rag_backend() == expected
