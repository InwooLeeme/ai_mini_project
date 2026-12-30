"""독립 자식 프로세스의 계측. 원본 앱·모델 동작과 호출 결과를 그대로 유지한다."""
import contextvars
from functools import wraps
import json
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlparse


class UsageRecorder:
    def __init__(self, output):
        self.output = Path(output)
        self.current = contextvars.ContextVar("evaluation_request", default=None)

    def append(self, name, value):
        with (self.output / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(value, ensure_ascii=False, default=str, allow_nan=False) + "\n")

    def capture(self, url, payload, response, elapsed, error=None, *, body=None, context=None, run=None):
        """body·context·run은 응답을 나중에 읽는 스트리밍 호출이 요청 시점의 값으로 넘긴다."""
        context = context or self.current.get()
        provider = _provider(url)
        if context is None or provider is None:
            return
        from eval.langsmith_usage import normalize_usage
        from langsmith import get_current_run_tree
        if body is None and response is not None and response.is_success:
            try:
                body = response.json()
            except (ValueError, TypeError):
                pass
        if not isinstance(body, dict):
            body = {}
        raw = (body.get("usage") if provider == "openai" else
               {"prompt_tokens": body.get("prompt_eval_count"), "completion_tokens": body.get("eval_count")})
        run = run or get_current_run_tree()
        row = {**context, "provider": provider, "requested_model": payload.get("model"),
               "resolved_model": body.get("model"), "usage": normalize_usage(raw),
               "http_status": response.status_code if response is not None else None,
               "elapsed_ms": elapsed, "llm_run_id": str(run.id) if run is not None else None}
        if error:
            row["error"] = type(error).__name__
        self.append("model-usage.jsonl", row)

    def wrap_sync(self, original):
        @wraps(original)
        def wrapped(url, *args, **kwargs):
            started, response, error = time.perf_counter(), None, None
            try:
                response = original(url, *args, **kwargs)
                return response
            except BaseException as exc:
                error = exc
                raise
            finally:
                self.capture(url, kwargs.get("json") or {}, response, (time.perf_counter() - started) * 1000, error)
        return wrapped

    def wrap_send(self, original):
        """AsyncClient.send를 감싼다. post와 stream이 모두 거치는 곳이라 호출마다 한 번만 기록된다."""
        @wraps(original)
        async def wrapped(client, request, *args, **kwargs):
            if self.current.get() is None or _provider(request.url) is None:
                return await original(client, request, *args, **kwargs)
            payload = json.loads(request.content)
            started, response, error = time.perf_counter(), None, None
            try:
                response = await original(client, request, *args, **kwargs)
            except BaseException as exc:
                error = exc
                raise
            finally:
                if response is None or not kwargs.get("stream"):
                    self.capture(request.url, payload, response, (time.perf_counter() - started) * 1000, error)
            if kwargs.get("stream"):
                self._observe_stream(request.url, payload, response, started)
            return response
        return wrapped

    def _observe_stream(self, url, payload, response, started):
        """앱이 읽는 조각을 그대로 넘기면서 모아 두었다가, 다 읽거나 닫을 때 한 번 기록한다."""
        from langsmith import get_current_run_tree
        context, run = self.current.get(), get_current_run_tree()
        original_bytes, original_close = response.aiter_bytes, response.aclose
        chunks, state = [], {"reading": False, "recorded": False}

        def record(error=None):
            if state["recorded"]:
                return
            state["recorded"] = True
            body = _stream_body(b"".join(chunks)) if response.is_success else {}
            self.capture(url, payload, response, (time.perf_counter() - started) * 1000, error,
                         body=body, context=context, run=run)

        async def aiter_bytes(chunk_size=None):
            source = original_bytes(chunk_size)
            error = None
            try:
                while True:
                    state["reading"] = True
                    try:
                        chunk = await anext(source)
                    except StopAsyncIteration:
                        break
                    finally:
                        state["reading"] = False
                    chunks.append(chunk)
                    yield chunk
            except GeneratorExit:
                raise
            except BaseException as exc:
                error = exc
                raise
            finally:
                record(error)

        async def aclose():
            try:
                await original_close()
            finally:
                # httpx는 마지막 조각을 넘기기 전에 스스로 닫는다. 그때는 다 읽은 뒤 기록한다.
                if not state["reading"]:
                    record()

        response.aiter_bytes, response.aclose = aiter_bytes, aclose


def _provider(url):
    if str(url) == "https://api.openai.com/v1/chat/completions":
        return "openai"
    return "ollama" if urlparse(str(url)).path == "/api/chat" else None


def _stream_body(content):
    """OpenAI SSE·Ollama NDJSON 조각에서 모델과 사용량만 모은다. 없는 값은 추정하지 않는다."""
    body = {}
    for line in content.split(b"\n"):
        try:
            chunk = json.loads(line.removeprefix(b"data:"))
        except ValueError:
            continue  # 빈 줄, [DONE], 도중에 끊긴 조각
        if isinstance(chunk, dict):
            for key in ("model", "usage", "prompt_eval_count", "eval_count"):
                if chunk.get(key) is not None:
                    body[key] = chunk[key]
    return body


def instrument_handler(original, recorder, plan, manifest):
    lookup = {(p["thread_id"], p["message"]): p for p in plan}

    async def recorded(app, message, thread_id):
        item = lookup[thread_id, message]
        identity = {k: item[k] for k in ("case_id", "turn", "repetition")}
        token = recorder.current.set(identity)
        observation = {**identity, "thread_id": thread_id, "query": message, "state": None}

        def finished(run):
            observation.update(source_run_id=str(run.id), trace_started_at=run.start_time.isoformat(),
                               trace_elapsed_ms=(run.end_time - run.start_time).total_seconds() * 1000 if run.end_time else None)

        try:
            state, run_id = await original(app, message, thread_id, langsmith_extra={
                "metadata": {**identity, "evaluation_run_id": manifest["run_id"], "evaluation_profile": "current",
                             "dataset_sha256": manifest["dataset_sha256"]}, "on_end": finished})
            observation.update(state=state, source_run_id=run_id)
            return state, run_id
        except BaseException as exc:
            observation["error"] = type(exc).__name__
            raise
        finally:
            recorder.append("evidence.jsonl", observation)
            recorder.current.reset(token)
    return recorded


def main():
    snapshot, output, port = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), int(sys.argv[3])
    # 계측 패키지는 이 실행기의 위치, 제품 모듈은 보존된 현재 소스에서 가져온다.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(snapshot))
    os.chdir(snapshot)
    import httpx
    import server
    import uvicorn
    from langsmith.run_trees import get_cached_client

    if Path(server.__file__).resolve() != snapshot / "server.py":
        raise RuntimeError("refusing non-snapshot server")
    recorder = UsageRecorder(output)
    httpx.post = recorder.wrap_sync(httpx.post)
    httpx.AsyncClient.send = recorder.wrap_send(httpx.AsyncClient.send)
    manifest = json.loads((output / "manifest.json").read_text())
    plan = json.loads((output / "request-plan.json").read_text())
    server._handle_chat = instrument_handler(server._handle_chat, recorder, plan, manifest)

    @server.app.get("/evaluation-identity")
    async def identity():
        return {"pid": os.getpid(), "run_directory": output.name}

    try:
        uvicorn.run(server.app, host="127.0.0.1", port=port, log_level="warning")
    finally:
        if os.environ.get("LANGSMITH_TRACING") == "true":
            get_cached_client().flush(timeout=10)


if __name__ == "__main__":
    main()
