"""LLM_BACKEND=claude — 실제 Claude API 백엔드 (openai_llm/ollama_llm과 동일 인터페이스).

fast(기본 claude-haiku-5-5)는 분류·분석·단순 대화, quality(기본 claude-sonnet-5-6)는
최종 답변 작성 전담이다. 원격 API이므로 요청마다 Claude Console 조직의 크레딧을 쓴다.

OpenAI 백엔드와 다른 점:
- temperature를 보내면 400으로 거부되어 결정성을 조절할 수 없다.
- 모델이 답변 전에 항상 사고(thinking)한다. 사고량은 effort로만 조절하고, 사고 토큰도
  max_tokens와 사용량에 포함된다. 응답에서는 text 블록만 답변으로 사용한다.
- JSON은 스키마로 강제하되 지원하지 않는 제약은 빼고 보낸다. 개수·범위는 파서가 검사한다.

비용(cost_usd)은 다른 백엔드와 같은 잣대로 비교하기 위한 '가상 단가 × 실측 토큰 수'이며
실제 차감액이 아니다.

사전 조건: 유효한 `ANTHROPIC_API_KEY` 환경변수(.env).
"""
import json
import os

import httpx
from langsmith import get_current_run_tree, traceable

from .analysis_policy import ANALYSIS_INSTRUCTIONS, analysis_facts
from .llm_http import MissingAPIKeyError, post_with_retry, shared_client, sse_data
from .llm_roles import (ROUTE_SCHEMA, ROUTE_SYSTEM, build_chat_prompt, parse_route,
                        rendered_prompt, token_usage)
from .run_metrics import track_call
from .writer import build_writer_prompt

CLAUDE_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"
MAX_TOKENS = 16000  # 사고 토큰을 포함한 상한이다. 실제로 생성한 만큼만 과금된다.
_UNSUPPORTED_SCHEMA_KEYS = {"minItems", "maxItems", "minimum", "maximum"}


def claude_schema(schema):
    """공통 스키마에서 API가 400으로 거부하는 제약을 빼고, 객체마다 필수인 설정을 넣는다."""
    if isinstance(schema, list):
        return [claude_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    converted = {key: claude_schema(value) for key, value in schema.items()
                 if key not in _UNSUPPORTED_SCHEMA_KEYS}
    if converted.get("type") == "object":
        converted["additionalProperties"] = False
    return converted


def _record_usage(raw: dict, model: str, requested_model: str) -> int:
    """실측 사용량을 현재 LLM 추적에 남기고 전체 토큰 수를 돌려준다. 없는 값은 추정하지 않는다."""
    counts = [raw.get(key) for key in ("input_tokens", "output_tokens")]
    valid = all(type(value) is int and value >= 0 for value in counts)
    # 캐시된 입력은 input_tokens에 포함되지 않으므로 더해야 전체 입력이 된다.
    cached = {key: raw[key] for key in ("cache_read_input_tokens", "cache_creation_input_tokens")
              if type(raw.get(key)) is int and raw[key] >= 0}
    inputs = counts[0] + sum(cached.values()) if valid else 0
    total = inputs + counts[1] if valid else 0
    run = get_current_run_tree()
    if run is not None and run.run_type == "llm":
        metadata = {"ls_provider": "anthropic", "ls_model_type": "chat", "ls_model_name": model,
                    "requested_model": requested_model,
                    "provider_usage_status": "recorded" if valid else "missing_or_invalid",
                    "legacy_cost_usd_semantics": "simulated_cost_usd"}
        if valid:
            metadata["usage_metadata"] = {
                "input_tokens": inputs, "output_tokens": counts[1], "total_tokens": total}
        run.add_metadata(metadata)
    return total


class ClaudeLLM:
    def __init__(self, model: str, usd_per_1k_tokens: float):
        self.name = f"claude:{model}"
        self.model = model
        self.usd_per_1k = usd_per_1k_tokens
        self.api_key = os.environ.get("ANTHROPIC_API_KEY", "")

    async def _post(self, system: str, user: str, *, effort: str, schema: dict | None = None,
                    stream: bool = False) -> httpx.Response:
        if not self.api_key:
            raise MissingAPIKeyError(
                "ANTHROPIC_API_KEY가 설정되지 않았습니다 — .env 또는 환경변수로 지정하세요.")
        output = {"effort": effort}
        if schema is not None:
            output["format"] = {"type": "json_schema", "schema": claude_schema(schema)}
        payload = {"model": self.model, "max_tokens": MAX_TOKENS, "system": system,
                   "messages": [{"role": "user", "content": user}], "output_config": output}
        if stream:
            payload["stream"] = True
        headers = {"x-api-key": self.api_key, "anthropic-version": API_VERSION}
        return await post_with_retry(shared_client(), CLAUDE_URL, stream=stream,
                                     json=payload, headers=headers)

    def _finish(self, text: str, model: str | None, raw_usage: dict,
                stop_reason: str | None) -> tuple[str, dict]:
        """거절되거나 잘린 응답도 사용량은 기록하되, 완성된 답변으로 쓰지 않는다."""
        tokens = _record_usage(raw_usage, model or self.model, self.model)
        if stop_reason != "end_turn":
            raise ValueError(f"Claude가 응답을 완료하지 못했습니다 (stop_reason={stop_reason})")
        return text, token_usage(self.name, tokens, self.usd_per_1k)

    async def _chat(self, system: str, user: str, *, stage: str, effort: str = "low",
                    schema: dict | None = None) -> tuple[str, dict]:
        with track_call(stage, self.model) as call:
            response = await self._post(system, user, effort=effort, schema=schema)
            response.raise_for_status()
            data = response.json()
            call.completed(data.get("usage") or {})
            # 사고 블록이 앞에 올 수 있어 위치가 아니라 종류로 고른다.
            text = "".join(block["text"] for block in data["content"] if block["type"] == "text")
            return self._finish(text, data.get("model"), call.usage, data.get("stop_reason"))

    async def _chat_stream(self, system: str, user: str, on_token=None, *, stage: str,
                           effort: str = "low") -> tuple[str, dict]:
        """사용자에게 보이는 답변을 생성되는 대로 on_token에 넘긴다. 받을 곳이 없으면 한 번에 받는다."""
        if on_token is None:
            content, usage = await self._chat(system, user, stage=stage, effort=effort)
        else:
            with track_call(stage, self.model) as call:
                def relay(piece):
                    call.token_received()
                    on_token(piece)
                response = await self._post(system, user, effort=effort, stream=True)
                try:
                    response.raise_for_status()
                    content, usage = await self._read_stream(response, relay, call)
                finally:
                    # 중단 뒤 받을 필요가 없는 연결을 정리한다. 끊어도 해당 요청의 비용은 청구될 수 있다.
                    await response.aclose()
        usage["prompt"] = rendered_prompt(system, user)
        return content, usage

    async def _read_stream(self, response: httpx.Response, on_token, call) -> tuple[str, dict]:
        pieces, model, raw_usage, stop_reason, done = [], None, {}, None, False
        async for data in sse_data(response):
            event = json.loads(data)
            kind = event.get("type")
            if kind == "content_block_delta" and event["delta"].get("type") == "text_delta":
                pieces.append(event["delta"]["text"])
                on_token(pieces[-1])
            elif kind == "message_start":
                model = event["message"].get("model")
                raw_usage = call.usage = dict(event["message"].get("usage") or {})
            elif kind == "message_delta":
                # 이 사용량은 증가분이 아니라 누적값이므로 더하지 않고 덮어쓴다.
                raw_usage.update(event.get("usage") or {})
                stop_reason = event["delta"].get("stop_reason") or stop_reason
            elif kind == "message_stop":
                done = True  # 본문을 끝까지 읽어야 연결이 재사용되므로 멈추지 않는다.
            elif kind == "error":
                raise httpx.RemoteProtocolError("모델이 답변 생성 중 오류를 보냈습니다")
            # ping과 사고 블록, 앞으로 추가될 이벤트는 답변이 아니므로 넘어간다.
        if not done:
            # 중간에 끊긴 답변을 완성본으로 검증·저장하지 않는다.
            raise httpx.RemoteProtocolError("모델 응답이 완료되기 전에 끊겼습니다")
        call.completed(raw_usage)
        return self._finish("".join(pieces), model, raw_usage, stop_reason)

    @traceable(run_type="llm", name="claude.review")
    async def review(self, query, draft, collected, targets):
        """검증기의 제한 시간 안에 끝나도록 사고량을 낮게 둔다."""
        from .validation import REVIEW_INSTRUCTIONS, REVIEW_SCHEMA, review_input
        return await self._chat(REVIEW_INSTRUCTIONS,
                                review_input(query, draft, collected, targets), schema=REVIEW_SCHEMA,
                                stage="검증")


class ClaudeFastLLM(ClaudeLLM):
    """분류·분석·단순 대화 전담 (저비용 모델, 기본 claude-haiku-5-5)."""

    @traceable(run_type="llm", name="claude_fast.route")
    async def route(self, query: str) -> tuple[dict, dict]:
        content, usage = await self._chat(ROUTE_SYSTEM, query, schema=ROUTE_SCHEMA, stage="분류")
        return parse_route(content, query), usage

    @traceable(run_type="llm", name="claude_fast.analyze")
    async def analyze(self, collected: list[dict]) -> tuple[str, dict]:
        """현재 관측의 비교 가설을 반환하며 RAG 실행을 막지 않는다."""
        return await self._chat(ANALYSIS_INSTRUCTIONS, analysis_facts(collected), stage="분석")

    @traceable(run_type="llm", name="claude_fast.chat")
    async def chat(self, query: str, history: list[dict], on_token=None) -> tuple[str, dict]:
        system, user = build_chat_prompt(query, history)
        return await self._chat_stream(system, user, on_token=on_token, stage="대화")


class ClaudeQualityLLM(ClaudeLLM):
    """최종 답변 작성 전담 (고품질 모델, 기본 claude-sonnet-5-6)."""

    @traceable(run_type="llm", name="claude_quality.write")
    async def write(self, query: str, collected: list[dict], attempt: int,
                    feedback: str | None, on_token=None) -> tuple[str, dict]:
        system, user = build_writer_prompt(query, collected, feedback)
        return await self._chat_stream(system, user, on_token=on_token, effort="medium", stage="작성")
