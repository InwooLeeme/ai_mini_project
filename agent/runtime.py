"""실행 환경을 조립하고 MCP·저장소의 수명을 같은 태스크에서 관리한다."""
import logging
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from .deps import SupervisorDeps
from .evidence import MCPEvidenceCollector
from .model_factory import build_llms, build_answer_validator
from .graph import build_graph
from .llm_http import close_shared_client
from .mcp_client import MCPClient
from .session_store import SqliteSessionStore
from .rag import build_retriever

logger = logging.getLogger(__name__)


@dataclass
class AgentRuntime:
    """HTTP 요청이 공유하는 의존성과 실행 그래프를 묶는다."""

    deps: SupervisorDeps
    graph: Any
    llm_backend: str


def _flush_traces():
    """기존 종료 동작처럼 추적 전송을 마무리하되 전송 실패로 종료를 막지 않는다."""
    try:
        from langchain_core.tracers.langchain import wait_for_all_tracers
        wait_for_all_tracers()
    except Exception:
        pass


async def default_retriever(mcp):
    """fake 백엔드는 외부 서비스 없이 켜져야 하므로, 명시한 경우에만 RAG 모델을 연결한다."""
    if os.environ.get("LLM_BACKEND", "fake") == "fake" and not os.environ.get("RAG_BACKEND"):
        logger.warning("fake 백엔드: 런북 RAG 대신 규칙 기반 조회를 사용합니다 (RAG_BACKEND로 변경)")
        return None
    return await build_retriever(mcp)


@asynccontextmanager
async def create_runtime(
    *, mcp_factory: Callable = MCPClient,
    llm_factory: Callable = build_llms,
    session_store_factory: Callable = SqliteSessionStore,
    retriever_factory: Callable | None = default_retriever,
):
    """서버 수명당 한 번 조립하며, 조립·실행 실패 시에도 만든 자원을 정리한다.

    생성 함수를 전달하면 통신과 저장 방식을 교체할 수 있다. MCP의 AnyIO
    취소 범위를 지키기 위해 시작과 종료를 별도 태스크로 분리하지 않는다.
    """
    mcp = mcp_factory()
    store = None
    try:
        await mcp.start()
        backend, fast_llm, quality_llm = llm_factory()
        store = session_store_factory()
        deps = SupervisorDeps(
            fast_llm=fast_llm, quality_llm=quality_llm, mcp=mcp,
            session_store=store, version=os.environ.get("SUPERVISOR_VERSION", "v2"),
            evidence_collector=MCPEvidenceCollector(mcp),
        )
        if deps.version == "v2":
            deps.answer_validator = build_answer_validator(backend, quality_llm)
        if deps.version == "v2" and retriever_factory is not None:
            deps.runbook_retriever = await retriever_factory(mcp)
        graph = build_graph(deps) if deps.version == "v2" else None
        yield AgentRuntime(deps=deps, graph=graph, llm_backend=backend)
    finally:
        # MCP 종료가 실패해도 저장소 정리와 추적 전송은 각각 시도한다.
        try:
            await mcp.stop()
        finally:
            try:
                if store is not None:
                    store.close()
            finally:
                try:
                    await close_shared_client()
                finally:
                    _flush_traces()
