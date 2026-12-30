"""장애 진단 LangGraph 그래프.

prepare_request(확인 재개) → route → (chat 직행 | incident 파이프라인)
incident: resolve_targets(불명확하면 확인 요청으로 종료)
          → plan(대상별 조사 작업) → gate(권위 게이트) → research(가드+병렬+재시도)
          → replan_check(RAG·필요한 분석 병렬 실행 및 합류) → write
          → validate(반려 시 재작성) → finalize
검색기를 주입하지 않은 기존 비교 경로는 재조사 → analysis 순서를 유지한다.

모든 노드는 SupervisorDeps를 functools.partial로 주입받는다.
각 노드는 @traceable로 LangSmith에 계층 트리로 기록된다.
"""
import asyncio
import logging
import math
from collections import Counter
from functools import partial
from typing import TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, StateGraph
from langsmith import traceable

from .deps import SupervisorDeps
from .validation import AnswerValidator, healthy_answer, issue_records, limited_answer
from .evidence import ResearchTask
from .analysis_policy import comparison_requested
from .targets import (KNOWN_SYSTEMS, classify_followup, confirmation_suggestions, confirmed_query, is_runbook_request,
                      load_runbook_titles, research_tasks, resolve_followup, resolve_targets,
                      with_previous_question)

logger = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    query: str
    thread_id: str
    history: list[dict]
    route: str
    needs_analysis: bool
    tasks: list[dict]
    gate_removed: int
    collected: list[dict]
    replan_rounds: int
    retry_count: int
    parallel_elapsed: float
    draft: str
    validation_attempts: int
    validation_feedback: str
    final: str
    last_prompt: str
    cost_usd: float
    events: list[dict]
    retrieval: dict
    resolved_targets: list[str]
    resumed_target: bool
    own_query: str  # 이전 질문을 덧붙이지 않은 이번 요청
    diagnosis_query: str  # 다음 후속 질문이 이어받을, 증상이 담긴 질문
    inherited_target: bool
    followup_suggestions: list[str]
    pending_request_id: str
    runbook_only: bool
    validation_status: str
    validation_result: dict


def _cost(state: AgentState, usage: dict) -> float:
    return round(state.get("cost_usd", 0.0) + usage["usd"], 6)


def _confirmation(state: AgentState, query: str, previous=None) -> dict:
    """조사 대신 선택지를 반환한다. 추천 시스템도 사용자가 선택하기 전에는 조회하지 않는다."""
    resolved = resolve_targets(query)
    suggestions = (confirmation_suggestions(query, previous.targets if previous else ())
                   or state.get("followup_suggestions", []))
    event = {"type": "TargetConfirmationRequired", "reason": resolved.reason,
             "choices": sorted(KNOWN_SYSTEMS), "suggestions": suggestions}
    hint = f" 혹시 {', '.join(suggestions)}를 말씀하셨나요?" if suggestions else ""
    reply = ("진단할 대상 시스템을 확인해 주세요." + hint
             + "\n선택 가능: " + ", ".join(sorted(KNOWN_SYSTEMS))
             + "\n시스템 이름을 선택하거나 여러 이름을 함께 입력해 주세요. 취소도 가능합니다.")
    return {"final": reply, "events": state.get("events", []) + [event]}


def _continue_diagnosis(state: AgentState, previous) -> dict:
    """후속 질문에 이전 진단의 대상과 질문을 잇는다. 관측은 이어받지 않고 다시 조회한다."""
    followup = resolve_followup(state["query"], previous.targets) if previous else None
    if followup is None:
        return {}
    if not followup.targets:
        return {"followup_suggestions": list(followup.suggestions)}
    own = confirmed_query(state["query"], followup.targets)
    query, question = with_previous_question(own, state["query"], previous.query)
    return {"query": query, "own_query": own, "diagnosis_query": question,
            "resolved_targets": list(followup.targets), "inherited_target": True,
            "events": state.get("events", []) + [
                {"type": "PreviousTargetReused", "targets": list(followup.targets)}]}


@traceable(name="prepare_request_node")
async def prepare_request_node(state: AgentState, deps: SupervisorDeps) -> dict:
    """확인 대기의 선택·취소·새 질문을 구분한다. 선택은 원래 증상을 보존해 재개한다."""
    thread = state.get("thread_id")
    store = getattr(deps, "session_store", None)
    if thread is None or store is None:
        return {}
    previous = store.last_diagnosis(thread)
    pending = store.pending_target(thread)
    if pending is None:
        return _continue_diagnosis(state, previous)
    decision = classify_followup(state["query"])
    if decision.kind == "cancel":
        store.clear_pending_target(thread, expected_request_id=pending.request_id)
        return {"final": "대상 시스템 확인을 취소했습니다. 새 질문을 입력해 주세요.",
                "events": state.get("events", []) + [{"type": "TargetConfirmationCancelled"}]}
    if decision.kind == "select":
        # 원문에 오타·배제 표현이 남아 있어도 이번에 확정한 목록을 실행 기준으로 삼는다.
        own = query = confirmed_query(pending.query, decision.targets)
        question = pending.query
        if (previous and set(decision.targets) <= set(previous.targets)
                and resolve_followup(pending.query, previous.targets)):
            query, question = with_previous_question(own, pending.query, previous.query)
        return {"query": query, "own_query": own, "diagnosis_query": question,
                "resolved_targets": list(decision.targets), "resumed_target": True,
                "pending_request_id": pending.request_id}
    if decision.kind == "clarify":
        return _confirmation(state, pending.query, previous)
    store.clear_pending_target(thread, expected_request_id=pending.request_id)
    return _continue_diagnosis(state, previous)


@traceable(name="route_node")
async def route_node(state: AgentState, deps: SupervisorDeps, *, runbook_titles: tuple[str, ...]) -> dict:
    """모든 쿼리가 무거운 파이프라인을 탈 필요는 없다."""
    runbook_only = is_runbook_request(state["query"], runbook_titles)
    if (state.get("resumed_target") or state.get("inherited_target")
            or state.get("followup_suggestions") or runbook_only):
        # 시스템 이름만 고른 응답이나 이전 진단에 이어진 질문을 일반 대화로 오분류하지 않는다.
        result, usage = {"route": "incident", "needs_analysis": False}, {"usd": 0}
    else:
        result, usage = await deps.fast_llm.route(state["query"])
    event = {"type": "RouteDecided", "route": result["route"]}
    return {"route": result["route"], "needs_analysis": result["needs_analysis"],
            "runbook_only": runbook_only,
            "cost_usd": _cost(state, usage),
            "events": state.get("events", []) + [event]}


@traceable(name="resolve_targets_node")
async def resolve_targets_node(state: AgentState, deps: SupervisorDeps) -> dict:
    """진단 경로에서 대상이 불확실하면 MCP·RAG·작성 모델 실행 전에 멈춘다."""
    if state.get("runbook_only"):
        if getattr(deps, "runbook_retriever", None) is None:
            return {"final": "런북 검색 기능이 활성화되어 있지 않습니다. 검색 설정을 확인해 주세요."}
        return {"resolved_targets": []}
    if state.get("resumed_target") or state.get("inherited_target"):
        return {}
    resolved = resolve_targets(state["query"])
    if resolved.reason is None:
        return {"resolved_targets": list(resolved.targets)}
    if state.get("thread_id") is not None and getattr(deps, "session_store", None) is not None:
        deps.session_store.set_pending_target(state["thread_id"], state["query"])
    return _confirmation(state, state["query"])


@traceable(name="chat_answer_node")
async def chat_answer_node(state: AgentState, deps: SupervisorDeps) -> dict:
    """일반 대화 경로 — 히스토리 기반 응답.

    토큰 단위 스트리밍 — get_stream_writer()는 /chat/stream처럼 custom 모드로 소비될
    때만 실제로 전송되고, /chat(ainvoke)처럼 스트리밍하지 않는 호출에서는 자동으로
    no-op이 된다."""
    writer = get_stream_writer()
    reply, usage = await deps.fast_llm.chat(
        state["query"], state.get("history", []),
        on_token=lambda piece: writer({"type": "AnswerToken", "delta": piece}))
    return {"final": reply, "last_prompt": usage.get("prompt"),
            "cost_usd": _cost(state, usage),
            "events": state["events"] + [{"type": "Finalize", "pipeline": "chat-direct"}]}


@traceable(name="plan_node")
async def plan_node(state: AgentState, deps: SupervisorDeps) -> dict:
    """확정된 대상마다 조사 작업을 만든다. 비교 분석은 다음 gate가 결정한다.

    대상과 분석 여부를 모두 코드가 정하므로 모델에 계획을 묻지 않는다."""
    targets = state["resolved_targets"]
    if (not state.get("runbook_only") and state.get("thread_id") is not None
            and getattr(deps, "session_store", None) is not None):
        # 진단이 도중에 실패해도 '그 서비스'가 더 오래된 대상을 가리키지 않도록 확정 직후 저장한다.
        deps.session_store.set_last_diagnosis(
            state["thread_id"], targets, state.get("diagnosis_query", state["query"]))
    tasks = research_tasks(targets)
    return {"tasks": tasks, "needs_analysis": False, "events": state["events"] + [
        {"type": "PlanCreated", "task_count": len(tasks), "targets": targets}]}


@traceable(name="gate_node")
async def gate_node(state: AgentState, deps: SupervisorDeps) -> dict:
    """사용자가 명시적으로 비교를 요청한 때만 분석 작업을 한 번 넣는다. 관측 수는 수집 후 검사한다."""
    tasks = state["tasks"]
    requested = comparison_requested(state.get("own_query", state["query"]), KNOWN_SYSTEMS)
    kept = [t for t in tasks if t["agent"] != "analysis"]
    analysis_tasks = [t for t in tasks if t["agent"] == "analysis"]
    removed = len(analysis_tasks) - (1 if requested and analysis_tasks else 0)
    if requested:
        kept.append({**(analysis_tasks[0] if analysis_tasks else {"id": "task-analysis"}),
                     "agent": "analysis", "kind": "pattern-analysis", "status": "pending"})
    event = {"type": "GateApplied", "removed_analysis_tasks": removed}
    return {"tasks": kept, "gate_removed": removed, "needs_analysis": requested,
            "events": state["events"] + [event]}


@traceable(name="research_node")
async def research_node(state: AgentState, deps: SupervisorDeps) -> dict:
    """대기 중 조사 작업을 수집기에 맡기고 성공한 결과를 상태·이벤트에 반영한다."""
    tasks = state["tasks"]
    research_indices = [i for i, t in enumerate(tasks)
                        if t["agent"] == "research" and t["status"] == "pending"]
    # 실행할 작업이 없으면 수집을 건너뛴다.
    if not research_indices:
        return {"events": state["events"] +
                [{"type": "ResearchSkipped", "reason": "pending research task 0개"}]}

    batch = await deps.evidence_collector.collect([
        ResearchTask(i, tasks[i]["kind"], tasks[i]["target"]) for i in research_indices
    ])

    # 전체 수집 성공 후에만 복사본을 갱신하므로 실패 시 기존 상태가 유지된다.
    retry_total = state.get("retry_count", 0)
    new_tasks = [dict(t) for t in tasks]
    collected = list(state.get("collected", []))
    events = list(state["events"])
    for item in batch.items:
        new_tasks[item.index]["status"] = "done"
        collected.append({"source": item.source, "data": item.data})
        retry_total += item.retries
        events.append({"type": "TaskCompleted", "id": new_tasks[item.index]["id"],
                       "source": item.source, "target": new_tasks[item.index]["target"],
                       "retries": item.retries})
    return {"tasks": new_tasks, "collected": collected, "retry_count": retry_total,
            "parallel_elapsed": batch.elapsed, "events": events}


# 수집된 모니터링 결과(상태·알림 문구)를 보고 어떤 runbook이 맞는지 고른다. LLM에게
# 다시 묻는 대신 코드 레벨 규칙으로 판단한다 — gate·replan과 같은 설계
# 원칙: 모델의 판단을 그대로 믿지 않고, 실측 데이터로 검증 가능한 결정은 코드가 내린다.
_INCIDENT_TYPE_RULES = [
    ("latency", "high-latency"),
    ("pool", "high-latency"),
    ("cpu", "cpu-spike"),
    ("memory", "memory-leak"),
    ("heap", "memory-leak"),
    ("timeout", "network-timeout"),
    ("network", "network-timeout"),
    ("disk", "disk-full"),
    ("down", "db-down"),
]


def _classify_incident_type(collected: list[dict]) -> str:
    text = " ".join(
        f"{c['data'].get('status', '')} " + " ".join(c["data"].get("alerts", []))
        for c in collected if c.get("source") == "monitoring"
    ).lower()
    for keyword, incident_type in _INCIDENT_TYPE_RULES:
        if keyword in text:
            return incident_type
    return "db-down"   # 매칭되는 증상이 없으면 가장 일반적인 장애 대응 절차로 폴백


@traceable(name="replan_check_node")
async def replan_check_node(state: AgentState, deps: SupervisorDeps) -> dict:
    """수집 관측으로 RAG 근거를 조회한다. 검색기 미주입 시 기존 비교 경로를 사용한다."""
    retriever = getattr(deps, "runbook_retriever", None)
    if retriever is not None:
        observations = [c["data"] for c in state.get("collected", [])
                        if c["source"] == "monitoring"]
        try:
            result = await retriever.search(state["query"], observations)
        except Exception as error:
            # 검색 장애로 이미 수집한 관측까지 버리지 않는다. 근거 없음과는 구분해 알린다.
            logger.warning("런북 검색 실패: 관측만으로 답변합니다", exc_info=True)
            return {"collected": state.get("collected", []), "replan_rounds": 1,
                    "retrieval": {"document_ids": [], "candidates": [],
                                  "reason": "retrieval_failed", "usage": {}},
                    "events": state["events"] + [
                        {"type": "RunbookSearchFailed", "error_type": type(error).__name__}]}
        documents = [{"source": "runbook", "data": doc.text,
                      "document_id": doc.document_id, "uri": doc.uri}
                     for doc in result.documents]
        retrieval = {"document_ids": [d.document_id for d in result.documents],
                     "candidates": result.candidates, "reason": result.reason,
                     "usage": result.usage}
        events = state["events"] + [{"type": "RunbookRetrieved", **retrieval}]
        events.append({"type": "ReplanCheck", "round": 1, "is_sufficient": True,
                       "reason": "retrieval_complete" if documents else "no_relevant_runbook"})
        return {"collected": state.get("collected", []) + documents, "retrieval": retrieval,
                "replan_rounds": 1, "events": events}
    has_runbook = any(c["source"] == "runbook" for c in state.get("collected", []))
    rounds = state.get("replan_rounds", 0)
    if has_runbook or rounds >= 1:
        verdict = {"type": "ReplanCheck", "round": rounds, "is_sufficient": True}
        return {"events": state["events"] + [verdict]}
    incident_type = _classify_incident_type(state.get("collected", []))
    gap_task = {"id": "task-gap-runbook", "agent": "research", "kind": "runbook",
                "target": incident_type, "status": "pending"}
    verdict = {"type": "ReplanCheck", "round": rounds, "is_sufficient": False,
               "gap_task": gap_task["id"], "target": incident_type}
    return {"tasks": state["tasks"] + [gap_task], "replan_rounds": rounds + 1,
            "events": state["events"] + [verdict]}


@traceable(name="analysis_node")
async def analysis_node(state: AgentState, deps: SupervisorDeps) -> dict:
    """명시적 비교 요청과 서로 다른 두 시스템의 관측이 모두 있을 때만 분석한다."""
    tasks = state["tasks"]
    pending = [t for t in tasks if t["agent"] == "analysis" and t["status"] == "pending"]
    observations = {}
    for item in state.get("collected", []):
        if item["source"] == "monitoring":
            name = item["data"].get("system_name")
            if isinstance(name, str) and name.strip():
                observations[name] = item
    reason = None
    if not comparison_requested(state.get("own_query", state["query"]), KNOWN_SYSTEMS):
        reason = "explicit_comparison_not_requested"
    elif len(observations) < 2:
        reason = "insufficient_system_observations"
    elif not pending:
        reason = "no_pending_analysis"
    if reason:
        return {"tasks": [{**t, "status": "skipped"} if t in pending else dict(t) for t in tasks],
                "needs_analysis": False,
                "events": state["events"] + [{"type": "AnalysisSkipped", "reason": reason}]}
    summary, usage = await deps.fast_llm.analyze(list(observations.values()))
    new_tasks = [dict(t) for t in tasks]
    for t in new_tasks:
        if t["agent"] == "analysis" and t["status"] == "pending":
            t["status"] = "done"
    collected = state.get("collected", []) + [{"source": "analysis", "data": summary}]
    event = {"type": "AnalysisCompleted", "length": len(summary)}
    return {"tasks": new_tasks, "collected": collected,
            "cost_usd": _cost(state, usage), "events": state["events"] + [event]}


@traceable(name="prepare_evidence_node")
async def prepare_evidence_node(state: AgentState, deps: SupervisorDeps) -> dict:
    """두 읽기 작업을 겹쳐 실행하고, 성공한 결과만 한 번 상태에 합친다."""
    if getattr(deps, "runbook_retriever", None) is None:
        return await replan_check_node(state, deps)
    jobs = [asyncio.create_task(replan_check_node(state, deps)),
            asyncio.create_task(analysis_node(state, deps))]
    try:
        retrieval, analysis = await asyncio.gather(*jobs)
    except BaseException:
        # gather는 한쪽 실패 시 다른 쪽을 자동 정리하지 않는다. 요청 취소도 같은 정책이다.
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        raise
    # 노드는 원본 상태를 읽고 새 목록을 반환한다. 공통 접두부는 한 번만 보존한다.
    collected = state.get("collected", [])
    events = state["events"]
    return {
        **retrieval, **analysis,
        "collected": retrieval["collected"] + analysis.get("collected", collected)[len(collected):],
        "events": retrieval["events"] + analysis["events"][len(events):],
    }


@traceable(name="write_node")
async def write_node(state: AgentState, deps: SupervisorDeps) -> dict:
    """고품질 모델로 초안 작성 (1차는 의도적 저품질).

    토큰마다 attempt 번호를 같이 실어 보낸다 — validate가 반려해 재작성(attempt 증가)
    될 때 프론트가 새 말풍선으로 끊어서 보여줄 수 있게 하기 위함(재작성 과정을
    그대로 노출)."""
    attempt = state.get("validation_attempts", 0) + 1
    writer = get_stream_writer()
    no_runbook = "retrieval" in state and not state["retrieval"]["document_ids"]
    failed = no_runbook and state["retrieval"].get("reason") == "retrieval_failed"
    # 이상이 관측됐으면 런북이 없어도 관측으로 원인을 진단한다. 조치 절차가 없다는 것은 작성 지시와 검증이 다룬다.
    abnormal = any(c["source"] == "monitoring" and c["data"]["status"] in ("degraded", "down")
                   for c in state.get("collected", []))
    if no_runbook and (failed or not abnormal):
        # 관측도 절차도 없으면 생성 모델이 빈 근거를 임의 조치로 채우지 못하도록 고정된 문구로 답한다.
        healthy = None if failed else healthy_answer(state.get("collected", []), state.get("resolved_targets", []))
        if healthy:
            draft = healthy
        elif failed:
            draft = limited_answer(
                state.get("collected", []), state.get("resolved_targets", []),
                reason="런북 검색에 실패해 대응 절차를 확인하지 못했습니다. 원인과 조치를 확정하지 않습니다.")
        else:
            draft = ("1) " + ", ".join(state.get("resolved_targets", [])) + " 현재 질문과 관측에 맞는 런북 근거를 찾지 못했습니다. "
                     "2) 구체적인 증상·오류 메시지·발생 시점을 확인하고 해당 대응 문서를 확보해 주세요. "
                     "3) 근거 확인 전에는 특정 원인이나 조치를 확정할 수 없습니다.")
        writer({"type": "AnswerToken", "attempt": attempt, "phase": "draft", "delta": draft})
        # 코드에 고정된 안내문은 검토할 주장이 없다. 모델이 잘못 반려하면 같은 문장을 다시 검토하게 된다.
        return {"draft": draft, "last_prompt": None, "validation_status": "passed" if healthy else "limited", "events": state["events"] + [
            {"type": "DraftWritten", "attempt": attempt, "length": len(draft)}]}
    feedback = state.get("validation_feedback")
    if feedback:
        # 이전 초안 없이 반려 사유만 주면 처음부터 다시 써서 통과했던 내용까지 달라진다.
        feedback += ("\n\n## 이전 초안 (지적된 부분만 고치고 나머지 내용은 유지)\n" + state["draft"])
    draft, usage = await deps.quality_llm.write(
        state["query"], state.get("collected", []),
        attempt, feedback,
        on_token=lambda piece: writer(
            {"type": "AnswerToken", "attempt": attempt, "phase": "draft", "delta": piece}))
    return {"draft": draft, "last_prompt": usage.get("prompt"),
            "cost_usd": _cost(state, usage),
            "events": state["events"] + [{"type": "DraftWritten", "attempt": attempt,
                                          "length": len(draft)}]}


@traceable(name="validate_node")
async def validate_node(state: AgentState, deps: SupervisorDeps, *, validator=None) -> dict:
    """규칙·의미 검토를 통과한 초안만 확정한다. 검증 불가는 제한된 답변으로 종료한다."""
    validator = validator or AnswerValidator(deps.quality_llm)
    attempts = state.get("validation_attempts", 0) + 1
    result = await validator.validate(state["query"], state["draft"],
                                      state.get("collected", []), state.get("resolved_targets", []))
    passed = result.status == "passed"
    issue_counts = Counter(issue.code for issue in result.issues)
    # 같은 종류의 지적이 줄지 않으면 다시 써도 나아질 근거가 없으므로 비용을 더 쓰지 않는다.
    previous = Counter(issue["code"] for issue in state.get("validation_result", {}).get("issues", []))
    stalled = bool(previous) and issue_counts.keys() == previous.keys() and issue_counts >= previous
    limited = not passed and (attempts >= 3 or stalled or result.status == "unavailable")
    status = "limited" if limited else result.status
    detail = {"status": status, "review_status": result.status,
              "issues": issue_records(result), "checks": list(result.checks),
              "review_called": result.review_called, "usage": result.usage,
              "elapsed_ms": result.elapsed_ms}
    verdict = "합격" if passed else "제한된 답변" if limited else "불합격"
    event = {"type": "Validation", "attempt": attempts, "verdict": verdict, **detail}
    update = {"validation_attempts": attempts, "validation_status": status,
              "validation_result": detail,
              "validation_feedback": None if passed or limited else result.feedback(),
              "events": state["events"] + [event]}
    usd = result.usage.get("usd")
    if isinstance(usd, (int, float)) and not isinstance(usd, bool) and math.isfinite(usd) and usd >= 0:
        update["cost_usd"] = _cost(state, {"usd": usd})
    if limited:
        update["draft"] = limited_answer(state.get("collected", []), state.get("resolved_targets", []))
    return update


@traceable(name="finalize_node")
async def finalize_node(state: AgentState, deps: SupervisorDeps) -> dict:
    if state.get("resumed_target") and state.get("thread_id") is not None:
        deps.session_store.clear_pending_target(
            state["thread_id"], expected_request_id=state["pending_request_id"])
    return {"final": state["draft"],
            "events": state["events"] + [{"type": "Finalize", "pipeline": "incident-v2"}]}


def _after_route(state: AgentState) -> str:
    return "chat_answer" if state["route"] == "chat" else "resolve_targets"


def _after_replan_check(state: AgentState) -> str:
    if "retrieval" in state:
        return "write"  # RAG 경로는 분석까지 합류했으므로 다시 실행하지 않는다.
    last = state["events"][-1]
    return "analysis" if last.get("is_sufficient") else "research"


def _after_write(state: AgentState) -> str:
    return "finalize" if state.get("validation_status") in ("limited", "passed") else "validate"


def _after_validate(state: AgentState) -> str:
    return "finalize" if state.get("validation_feedback") is None else "write"


def build_graph(deps: SupervisorDeps):
    g = StateGraph(AgentState)
    node = lambda fn: partial(fn, deps=deps)
    g.add_node("prepare_request", node(prepare_request_node))
    g.add_node("resolve_targets", node(resolve_targets_node))
    g.add_node("route", partial(route_node, deps=deps,
                               runbook_titles=load_runbook_titles(getattr(deps, "runbook_retriever", None))))
    g.add_node("chat_answer", node(chat_answer_node))
    g.add_node("plan", node(plan_node))
    g.add_node("gate", node(gate_node))
    g.add_node("research", node(research_node))
    g.add_node("replan_check", node(prepare_evidence_node))
    g.add_node("analysis", node(analysis_node))
    g.add_node("write", node(write_node))
    g.add_node("validate", partial(validate_node, deps=deps,
                                   validator=getattr(deps, "answer_validator", None) or AnswerValidator(deps.quality_llm)))
    g.add_node("finalize", node(finalize_node))

    g.set_entry_point("prepare_request")
    g.add_conditional_edges("prepare_request",
                            lambda s: END if s.get("final") else "route",
                            {END: END, "route": "route"})
    g.add_conditional_edges("route", _after_route,
                            {"chat_answer": "chat_answer", "resolve_targets": "resolve_targets"})
    g.add_conditional_edges("resolve_targets",
                            lambda s: END if s.get("final") else "plan",
                            {END: END, "plan": "plan"})
    g.add_edge("chat_answer", END)
    g.add_edge("plan", "gate")
    g.add_edge("gate", "research")
    g.add_edge("research", "replan_check")
    g.add_conditional_edges("replan_check", _after_replan_check,
                            {"analysis": "analysis", "research": "research", "write": "write"})
    g.add_edge("analysis", "write")
    g.add_conditional_edges("write", _after_write,
                            {"finalize": "finalize", "validate": "validate"})
    g.add_conditional_edges("validate", _after_validate,
                            {"finalize": "finalize", "write": "write"})
    g.add_edge("finalize", END)
    return g.compile()
