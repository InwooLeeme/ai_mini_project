"""all_total 통합 실습 — FastAPI 백엔드 (Wave 1·3·12·14 축 + 전체 조립).

- Wave 1  : lifespan에서 Agent 번들(MCP 연결·LLM·그래프)을 프로세스당 정확히 1회 생성,
            app.state로 모든 요청이 공유 (creation_count/instance_id로 증명)
- Wave 2  : mcp_server.py를 subprocess(stdio)로 기동해 연결 유지
- Wave 3  : GET /chat/stream — 그래프 실행 과정을 SSE 이벤트로 스트리밍
- Wave 12 : 대화 이력을 SQLite(session.db)에 저장 — 재시작해도 유지
- Wave 14 : SUPERVISOR_VERSION(v1/v2) 환경변수로 legacy/신형 파이프라인 즉시 전환
- LangSmith: 요청당 chat_request 루트 run 아래로 노드·LLM·MCP 호출이 계층 기록됨
"""
import asyncio
import json
import logging
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, aclosing, asynccontextmanager

from dotenv import load_dotenv

load_dotenv()   # LANGCHAIN_TRACING_V2 / API_KEY / PROJECT — import보다 먼저

import httpx
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree
from pydantic import BaseModel

from agent.mcp_errors import MCPCallError
from agent.request_guard import reject_cross_site
from agent.run_metrics import RunMetrics, start_run, prompt_version
from agent.runtime import AgentRuntime, create_runtime
from agent.supervisor_v1 import run_v1
from agent.targets import KNOWN_SYSTEMS, confirmation_suggestions

router = APIRouter()
logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):   # Wave 1 — Pydantic 요청 검증
    message: str
    thread_id: str = "default"


def create_app(
    *, runtime_factory: Callable[[], AbstractAsyncContextManager[AgentRuntime]] = create_runtime,
) -> FastAPI:
    """실행 환경 생성 함수를 주입받아 서로 독립적인 앱을 만든다."""
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        async with runtime_factory() as runtime:
            application.state.deps = runtime.deps
            application.state.graph = runtime.graph
            application.state.llm_backend = runtime.llm_backend
            application.state.instance_id = id(runtime.deps)
            application.state.creation_count += 1
            yield

    application = FastAPI(lifespan=lifespan)
    application.state.creation_count = 0
    application.include_router(router)
    return application


@router.get("/health")
async def health(request: Request):
    app = request.app
    deps = app.state.deps
    validator_model = deps.answer_validator.model if deps.answer_validator else deps.quality_llm
    return {"status": "ok", "instance_id": app.state.instance_id,
            "creation_count": app.state.creation_count,
            "supervisor_version": app.state.deps.version,
            "llm_backend": app.state.llm_backend,
            "fast_llm": app.state.deps.fast_llm.name,
            "quality_llm": app.state.deps.quality_llm.name,
            "validator_llm": getattr(validator_model, "name", None) if deps.version == "v2" else None}


@router.get("/version")
async def version(request: Request):
    app = request.app
    return {"supervisor_version": app.state.deps.version}


def _metadata(app: FastAPI, result: dict, run_id: str | None) -> dict:
    return {
        "route": result.get("route"),
        "task_count": len(result.get("tasks", [])),
        "gate_removed": result.get("gate_removed", 0),
        "replan_rounds": result.get("replan_rounds", 0),
        "retry_count": result.get("retry_count", 0),
        "parallel_elapsed": result.get("parallel_elapsed"),
        "validation_attempts": result.get("validation_attempts", 0),
        "cost_usd": result.get("cost_usd", 0.0),
        "llm_backend": app.state.llm_backend,
        "supervisor_version": app.state.deps.version,
        "instance_id": app.state.instance_id,
        "langsmith_run_id": run_id,
    }


@traceable(
    name="chat_request",
    # 앱은 실행 의존성이므로 기존 요청 추적 입력(message, thread_id)에 포함하지 않는다.
    process_inputs=lambda inputs: {key: value for key, value in inputs.items() if key != "app"},
)
async def _handle_chat(app: FastAPI, message: str, thread_id: str) -> tuple[dict, str | None]:
    deps = app.state.deps
    history = deps.session_store.load(thread_id)   # Wave 12
    if deps.version == "v2":
        result = await app.state.graph.ainvoke(
            {"query": message, "thread_id": thread_id, "history": history,
             "events": [], "cost_usd": 0.0})
    else:
        result = await run_v1(deps, message, thread_id, history)   # Wave 14
    deps.session_store.append(thread_id, "user", message)
    deps.session_store.append(
        thread_id, "assistant", result["final"], result.get("validation_status"))
    rt = get_current_run_tree()
    return result, (str(rt.id) if rt else None)


def _record_failure(app: FastAPI, message: str, thread_id: str, error: Exception) -> tuple[int, str]:
    """실패한 질문도 이력에 남기고, 내부 오류 내용 대신 사용자용 상태 코드·안내를 돌려준다."""
    logger.error("채팅 요청 처리 실패", exc_info=error)
    if isinstance(error, (httpx.HTTPError, TimeoutError, MCPCallError)):
        status, reply = 503, "모델 또는 모니터링 서비스에 연결하지 못해 답변을 만들지 못했습니다. 잠시 후 다시 시도해 주세요."
    else:
        status, reply = 500, "내부 오류로 답변을 만들지 못했습니다. 서버 로그를 확인해 주세요."
    store = app.state.deps.session_store
    store.append(thread_id, "user", message)
    store.append(thread_id, "assistant", reply)
    return status, reply


def _record_run(app: FastAPI, message: str, thread_id: str, status: str, metrics: RunMetrics) -> dict:
    """요청 하나의 기록을 저장하고, 화면에 보여줄 요약을 돌려준다. 모델 기록이 없으면 요약은 비어 있다."""
    record = metrics.record()
    app.state.deps.session_store.record_run(thread_id, message, status, prompt_version(), record)
    if not record["calls"]:
        return {}
    return {"usage": {"elapsed_ms": record["elapsed_ms"], "usd": record["usd"],
                      "model_calls": len(record["calls"])}}


@router.post("/chat", dependencies=[Depends(reject_cross_site)])
async def chat(req: ChatRequest, request: Request):
    metrics = start_run()
    try:
        result, run_id = await _handle_chat(request.app, req.message, req.thread_id)
    except Exception as error:
        _record_run(request.app, req.message, req.thread_id, "failed", metrics)
        status, reply = _record_failure(request.app, req.message, req.thread_id, error)
        raise HTTPException(status, reply) from error
    metrics.observe(result.get("events", []))
    usage = _record_run(request.app, req.message, req.thread_id,
                        result.get("validation_status") or "answered", metrics)
    return {"reply": result["final"], "events": result.get("events", []),
            "metadata": _metadata(request.app, result, run_id) | usage}


@router.get("/history")
async def history(request: Request, thread_id: str = "default"):
    """채팅 화면이 새로고침·재시작 뒤 이전 대화를 다시 그릴 수 있게 저장된 이력을 돌려준다."""
    store = request.app.state.deps.session_store
    result = {"messages": store.transcript(thread_id)}
    if pending := store.pending_target(thread_id):
        # 대상 확인을 기다리는 중이면 선택 버튼도 다시 그릴 수 있어야 한다.
        previous = store.last_diagnosis(thread_id)
        result["confirmation"] = {
            "choices": sorted(KNOWN_SYSTEMS),
            "suggestions": confirmation_suggestions(pending.query, previous.targets if previous else ())}
    return result


@router.get("/threads")
async def threads(request: Request):
    """채팅 화면이 만든 지난 대화를 최근 순으로 돌려준다. 직접 API로 만든 thread는 제외한다."""
    return {"threads": request.app.state.deps.session_store.threads("t-web-")}


async def _run_detached(source):
    """source를 별도 태스크에서 실행하고, 소비자가 멈추면 그 태스크를 취소한다.

    접속이 끊기면 Starlette가 거는 취소는 정리 중의 await까지 반복해서 끊는다. 그래프를 같은
    태스크에서 돌리면 LangGraph가 노드를 취소하지 못해 모델 호출이 끝까지 남는다.
    """
    queue, end = asyncio.Queue(), object()

    async def pump():
        try:
            async for item in source:
                queue.put_nowait(item)
        finally:
            queue.put_nowait(end)

    task = asyncio.create_task(pump())
    try:
        while (item := await queue.get()) is not end:
            yield item
        await task  # 실행 중 발생한 예외를 호출자에게 전달한다.
    finally:
        task.cancel()


@router.get("/chat/stream", dependencies=[Depends(reject_cross_site)])
async def chat_stream(request: Request, message: str, thread_id: str = "default"):
    """Wave 3 — 그래프의 노드별 진행 상황을 SSE로 스트리밍.

    이벤트마다 'data: {json}\\n\\n' 형태로 내려보내고 마지막에 data: [DONE] 센티널을
    보낸다. 처리 중 실패하면 type=Error 이벤트로 안내한 뒤 정상 종료한다. 프론트엔드는 \\n\\n 경계로 이벤트를 분리해 파싱해야 한다(Wave 3b).
    """
    app = request.app
    deps = app.state.deps
    saved = False
    metrics = None

    def save(reply: str, status: str | None = None) -> None:
        nonlocal saved
        saved = True
        deps.session_store.append(thread_id, "user", message)
        deps.session_store.append(thread_id, "assistant", reply, status)

    async def gen():
        history = deps.session_store.load(thread_id)
        if deps.version != "v2":
            result = await run_v1(deps, message, thread_id, history)
            for ev in result["events"]:
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'FinalAnswer', 'reply': result['final']}, ensure_ascii=False)}\n\n"
        else:
            seen = 0
            final = ""
            validation_status = None
            # stream_mode를 리스트로 주면 (mode, payload) 튜플이 나온다 — "updates"는
            # 노드가 끝날 때마다의 상태 델타, "custom"은 write_node/chat_answer_node가
            # get_stream_writer()로 실행 중에 즉시 흘려보내는 토큰(AnswerToken) 이벤트다.
            # 중단 시 실행 중인 모델 호출까지 바로 취소되도록 스트림을 명시적으로 닫는다.
            async with aclosing(_run_detached(app.state.graph.astream(
                    {"query": message, "thread_id": thread_id, "history": history,
                     "events": [], "cost_usd": 0.0}, stream_mode=["updates", "custom"]))) as updates:
                async for mode, payload in updates:
                    if mode == "custom":
                        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                        continue
                    for node_name, delta in payload.items():
                        # 확인 대기가 없는 준비 노드는 상태를 바꾸지 않아 None 업데이트가 온다.
                        if not delta:
                            continue
                        for ev in (delta.get("events") or [])[seen:]:
                            metrics.observe([ev])
                            ev = {**ev, "node": node_name}
                            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                        if delta.get("events"):
                            seen = len(delta["events"])
                        if delta.get("validation_status"):
                            validation_status = delta["validation_status"]
                        if delta.get("final"):
                            final = delta["final"]
            answer = {'type': 'FinalAnswer', 'reply': final}
            if validation_status is not None:
                answer['validation_status'] = validation_status
            answer |= _record_run(app, message, thread_id, validation_status or "answered", metrics)
            save(final, validation_status)  # 답변을 받자마자 화면을 닫아도 이력에 남도록 먼저 저장한다.
            yield f"data: {json.dumps(answer, ensure_ascii=False)}\n\n"

    async def guarded():
        nonlocal metrics
        metrics = start_run()
        try:
            async with aclosing(gen()) as frames:
                async for frame in frames:
                    yield frame
        except (asyncio.CancelledError, GeneratorExit):
            # 사용자가 중단하거나 화면을 닫았다. 다시 열었을 때 질문이 사라져 보이지 않게 남긴다.
            if not saved and deps.version == "v2":
                save("답변 생성을 중단했습니다.")
                _record_run(app, message, thread_id, "cancelled", metrics)
            raise
        except Exception as error:
            _record_run(app, message, thread_id, "failed", metrics)
            _, reply = _record_failure(app, message, thread_id, error)
            yield f"data: {json.dumps({'type': 'Error', 'message': reply}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(guarded(), media_type="text/event-stream")


# 기존 uvicorn server:app 진입점은 유지한다.
app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8100, log_level="warning")
