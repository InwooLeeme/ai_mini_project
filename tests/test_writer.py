"""Writer 추출 전후의 프롬프트와 공급자별 전송·콜백 계약을 고정한다."""
import asyncio
import copy
import json

import httpx
import pytest

from agent.openai_llm import OpenAIQualityLLM
from agent.ollama_llm import OllamaQualityLLM
from agent.validation import rule_issues
from agent.writer import build_writer_prompt, display_time


EXPECTED_SYSTEM = build_writer_prompt("", [], None)[0]

CASES = [
    pytest.param([], None, "## 사용자 요청\n상태 확인\n\n## 관측 결과와 참고 자료 (런북·분석은 실행 기록이 아님)\n<자료>\n\n</자료>", id="empty"),
    pytest.param([
        {"source": "monitoring", "data": {"system_name": "web-01", "status": "degraded",
         "cpu_percent": 91.0, "memory_percent": 89, "alerts": ["CPU high"],
         "last_checked": "2026-10-21T09:00:00"}},
        {"source": "runbook", "uri": "runbook://cpu", "data": " \n# CPU\n1. 확인\n "},
        {"source": "analysis", "data": "  공통 원인은 가설입니다.  "},
    ], "[temporal] 지속 여부를 확인하세요.",
        "## 사용자 요청\n상태 확인\n\n## 관측 결과와 참고 자료 (런북·분석은 실행 기록이 아님)\n<자료>\n"
        "- 모니터링 web-01: 상태=degraded, CPU 91.0%, 메모리 89%, "
        "조회 시각=2026-10-21 09:00:00, 알림 1건 ['CPU high']\n"
        "- runbook 참고 절차 (실행 결과 아님), 출처: runbook://cpu\n# CPU\n1. 확인\n"
        "- 패턴 분석: 공통 원인은 가설입니다.\n</자료>\n\n"
        "## 이전 초안에 대한 검증 반려 사유 (반드시 반영)\n[temporal] 지속 여부를 확인하세요.",
        id="evidence-and-feedback"),
    pytest.param([
        {"source": "runbook", "data": "  # 기존 문서  "},
        {"source": "ignored", "data": "포함하지 않을 근거"},
        {"source": "monitoring", "data": {"system_name": "cache-service", "status": "healthy",
         "cpu_percent": 20, "memory_percent": 30, "alerts": []}},
    ], "", "## 사용자 요청\n상태 확인\n\n## 관측 결과와 참고 자료 (런북·분석은 실행 기록이 아님)\n<자료>\n"
        "- runbook 참고 절차 (실행 결과 아님), 출처: (기존 문서)\n# 기존 문서\n"
        "- 모니터링 cache-service: 상태=healthy, CPU 20%, 메모리 30%, 조회 시각=미확인, 알림 0건 []\n</자료>",
        id="fallbacks-and-order"),
]


@pytest.mark.parametrize("collected,feedback,expected_user", CASES)
@pytest.mark.parametrize("backend", ["openai", "ollama"])
def test_writer_preserves_prompt_transport_usage_and_callback(monkeypatch, backend, collected, feedback, expected_user):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-key")
    requests, pieces = [], []
    original = copy.deepcopy(collected)

    def respond(request):
        requests.append(json.loads(request.content))
        if backend == "openai":
            chunks = [{"choices": [{"delta": {"content": "완성 "}}]},
                      {"choices": [{"delta": {"content": "답변"}}]},
                      {"choices": [], "usage": {
                          "prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}]
            frames = [json.dumps(c, ensure_ascii=False) for c in chunks] + ["[DONE]"]
            return httpx.Response(200, request=request, headers={"content-type": "text/event-stream"},
                                  content="".join(f"data: {frame}\n\n" for frame in frames))
        chunks = [{"message": {"content": "완성 "}, "done": False},
                  {"message": {"content": "답변"}, "done": True,
                   "prompt_eval_count": 100, "eval_count": 20}]
        return httpx.Response(200, request=request,
                              content="\n".join(json.dumps(c, ensure_ascii=False) for c in chunks))

    original_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original_client(
        transport=httpx.MockTransport(respond), **kw))
    model = (OpenAIQualityLLM if backend == "openai" else OllamaQualityLLM)("writer-model", 0.005)
    answer, usage = asyncio.run(model.write("상태 확인", collected, 2, feedback, on_token=pieces.append))
    assert collected == original
    assert answer == "완성 답변"
    assert pieces == ["완성 ", "답변"]
    assert len(requests) == 1
    assert requests[0]["messages"] == [
        {"role": "system", "content": EXPECTED_SYSTEM}, {"role": "user", "content": expected_user}]
    assert requests[0]["model"] == "writer-model"
    assert requests[0]["stream"] is True
    assert usage == {"model": f"{backend}:writer-model", "tokens": 120, "usd": 0.0006,
                     "prompt": f"[SYSTEM]\n{EXPECTED_SYSTEM}\n\n[USER]\n{expected_user}"}


@pytest.mark.parametrize("collected,feedback,expected_user", CASES)
def test_common_writer_prompt_is_pure_and_preserves_content(collected, feedback, expected_user):
    original = copy.deepcopy(collected)
    assert build_writer_prompt("상태 확인", collected, feedback) == (EXPECTED_SYSTEM, expected_user)
    assert collected == original


def test_format_puts_the_conclusion_first_and_keeps_safety_rules():
    parts = ["**결론:**", "1) **지금 할 일**", "2) **근거**", "3) **미확인**"]
    positions = [EXPECTED_SYSTEM.index(part) for part in parts]
    assert positions == sorted(positions)
    for rule in ("조건·임계값·미확인 표시를 빼지는 마라", "실행했다고 쓰지 마라", "단일 수치로 지속을 단정하지 마라",
                 "출처 URI를 표시하라", "모든 단계를 원문 순서대로"):
        assert rule in EXPECTED_SYSTEM


def observation(name, cpu, memory, alerts):
    return {"source": "monitoring", "data": {
        "system_name": name, "status": "degraded", "cpu_percent": cpu, "memory_percent": memory,
        "last_checked": "2026-12-30T12:04:20.006873", "alerts": alerts}}


PAYMENTS = observation("payments-service", 91.0, 55.0, ["CPU 91% (threshold 80%)"])
CACHE = observation("cache-service", 42.0, 89.0, ["memory usage climbing steadily over 6h"])
RUNBOOK = {"source": "runbook", "uri": "runbook://incident-response/cpu-spike",
           "data": "# Runbook: CPU 급증 대응 절차\n3. CPU가 90%를 넘고 지속되면 해당 인스턴스를 한 대 더 띄운다."}


@pytest.mark.parametrize("collected,targets,draft", [
    ([PAYMENTS, RUNBOOK], ["payments-service"],
     "**결론:** 지금 재시작하지 말고 CPU 급증이 지속되는지부터 확인하세요.\n\n"
     "1) **지금 할 일** (출처: runbook://incident-response/cpu-spike)\n"
     "   - CPU 시계열과 최근 배포 시점을 확인하세요.\n"
     "   - CPU 90% 초과가 지속되면 인스턴스를 한 대 더 띄우세요.\n\n"
     "2) **근거** payments-service CPU 91.0%, 메모리 55.0% (조회 12:04:20).\n\n"
     "3) **미확인** 급증이 지속되는지, 배포와 관련 있는지"),
    ([PAYMENTS, CACHE], ["payments-service", "cache-service"],
     "**결론:** 공통 원인은 확인되지 않았습니다. 두 서비스의 시계열부터 비교하세요.\n\n"
     "1) **지금 할 일**\n   - 두 서비스의 증상 시작 시각을 비교하세요.\n\n2) **근거**\n"
     "   - payments-service: CPU 91.0%, 메모리 55.0%\n"
     "   - cache-service: CPU 42.0%, 메모리 89.0%. cache-service의 모니터링 알림에 따르면 메모리가 6시간 동안 증가했습니다.\n\n"
     "3) **미확인** 두 증상이 같은 시각에 시작됐는지")])
def test_answer_in_the_new_format_passes_code_rules(collected, targets, draft):
    assert rule_issues(draft, collected, targets, "CPU 사용률이 너무 높아요") == []


@pytest.mark.parametrize("value,expected", [
    ("2026-12-30T12:04:20.006873", "2026-12-30 12:04:20"), ("2026-12-30T12:04:20+09:00", "2026-12-30 12:04:20"),
    (None, "미확인")])
def test_time_is_shown_to_the_second(value, expected):
    assert display_time(value) == expected
