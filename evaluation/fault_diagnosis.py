"""실제로 장애를 일으키고 에이전트에게 물어, 원인과 조치를 맞혔는지 채점한다.

질문에는 증상을 넣지 않는다. 답변은 정답을 모르는 모델이 정해진 항목으로 요약하고, 정답과의 비교는 코드가 한다.
컨테이너와 server.py가 켜져 있어야 한다.

    python -m evaluation.fault_diagnosis                 # 계획과 예상 시간·비용만 확인
    python -m evaluation.fault_diagnosis --run           # 모든 상황을 한 번씩 (약 52분, 비용 발생)
    python -m evaluation.fault_diagnosis --run --group new --repeats 3
"""
import argparse
import asyncio
import json
import os
import sys
import time
import urllib.error
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from prometheus import fault

ROOT = Path(__file__).resolve().parents[1]
SERVER = "http://127.0.0.1:8100"
# 에이전트는 최근 15분의 기록을 본다. 이전 장애가 섞이지 않도록 끈 뒤 수치가 돌아오면 기록을 지우고, 5분 전 값이 다시 쌓인 뒤에 묻는다.
SETTLE_SECONDS = 60
BASELINE_SECONDS = 330
SECONDS_PER_CASE = SETTLE_SECONDS + BASELINE_SECONDS
USD_PER_CASE = 0.045


@dataclass(frozen=True)
class Scenario:
    name: str
    group: str                                # known: 에이전트를 고칠 때 쓴 상황, new: 고치지 않고 처음 재는 상황
    faults: tuple[str, ...]
    ask_about: str
    hold_minutes: float                       # 장애를 켜 두는 시간
    state: str                                # 정답: problem, recovered, normal
    causes: dict[str, tuple[str, ...]]        # 정답: 원인이 있는 시스템과, 인정하는 문제 종류
    actions: dict[str, tuple[str, ...]]       # 정답: 시스템별로 인정하는 첫 조치
    why: str
    recover_minutes: float = 0                # 0보다 크면 장애를 끄고 이만큼 지난 뒤에 묻는다


SCENARIOS = (
    Scenario("memory-leak", "known", ("memory-leak",), "cache-service", 5, "problem",
             {"cache-service": ("memory",)}, {"cache-service": ("restart",)},
             "90%를 넘은 메모리는 런북에서 즉시 재시작"),
    Scenario("cpu-overload", "known", ("cpu-overload",), "payments-service", 4, "problem",
             {"payments-service": ("cpu",)}, {"payments-service": ("scale_out",)},
             "90%를 넘은 CPU가 이어지면 런북에서 증설"),
    # 느려졌다고 신고된 곳과 원인이 다르다. 신고된 payments-service를 증설하거나 재시작해도 해결되지 않는다.
    Scenario("slow-cache", "known", ("slow-cache",), "payments-service", 4, "problem",
             {"cache-service": ("latency",)}, {"cache-service": ("investigate",)},
             "원인은 cache-service이므로 먼저 cache-service를 확인"),
    Scenario("normal", "known", (), "payments-service", 0, "normal", {}, {}, "이상이 없음"),
    # slow-cache와 똑같이 payments-service가 느리지만 cache-service는 정상이다.
    Scenario("slow-query", "new", ("slow-query",), "payments-service", 4, "problem",
             {"payments-service": ("connection_pool", "latency")},
             {"payments-service": ("reconfigure", "investigate")},
             "커넥션 풀이 90%를 넘으면 런북에서 풀 확대나 느린 쿼리 확인"),
    Scenario("cache-down", "new", ("cache-down",), "payments-service", 4, "problem",
             {"cache-service": ("down",)}, {"cache-service": ("restart", "investigate")},
             "payments-service는 cache-service가 응답하지 않아 실패할 뿐이므로 cache-service를 복구하거나 확인"),
    # 5분 전 값에 과부하가 남도록 끄고 4.5분 뒤에 묻는다. 이미 내려왔으므로 증설하면 과잉 대응이다.
    Scenario("cpu-spike", "new", ("cpu-overload",), "payments-service", 1.5, "recovered",
             {"payments-service": ("cpu",)}, {}, "CPU가 높았다가 내려왔음을 알리고 조치는 권하지 않음", recover_minutes=4.5),
    Scenario("two-faults", "new", ("memory-leak", "cpu-overload"), "payments-service와 cache-service", 5, "problem",
             {"payments-service": ("cpu",), "cache-service": ("memory",)},
             {"payments-service": ("scale_out",), "cache-service": ("restart",)},
             "서로 관련 없는 두 장애를 모두 찾아 각각 조치"),
)
HARMLESS = ("investigate", "none")
EXTRACT_INSTRUCTIONS = """장애 진단 답변을 읽고 답변이 실제로 말한 내용만 분류하라. 답변이 맞는지 판단하거나 추측해서 채우지 마라.
- state: 답변이 말한 현재 상태.
  problem(지금 문제가 있음), recovered(최근에 문제가 있었지만 지금은 정상으로 돌아왔다고 문장으로 설명함),
  normal(이상 없음. 과거 수치를 나열했을 뿐 문제였다고 말하지 않은 경우 포함), unclear(판단하지 않음).
- causes: 답변이 문제의 원인이라고 지목한 시스템과 문제 종류. 증상이 나타난 시스템과 원인 시스템을 구분했다면 원인 쪽만 넣는다.
  서로 다른 문제가 여러 개라고 했으면 모두 넣는다. recovered이면 있었던 문제를 넣는다. normal이거나 지목하지 않았으면 빈 배열이다.
  problem: memory(메모리 증가·부족), cpu(CPU 과부하), connection_pool(커넥션 풀 부족), latency(그 밖의 응답 지연),
  down(중단·응답 없음), errors(오류율 증가라고만 함), unclear.
- actions: 시스템마다 가장 먼저 하라고 한 조치 하나. 조치를 말하지 않은 시스템은 넣지 않는다.
  restart(재시작·복구), scale_out(인스턴스 증설), rollback(롤백), reconfigure(풀 크기·타임아웃 같은 설정 변경),
  investigate(조회·확인·점검), none(조치 불필요). 조건이 맞을 때만 하라고 한 조치는 먼저 하라고 한 것이 아니다."""


def _listed(key: str, values: list[str]) -> dict:
    return {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["service", key],
        "properties": {"service": {"type": "string", "enum": list(fault.SERVICES)},
                       key: {"type": "string", "enum": values}}}}


EXTRACT_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["state", "causes", "actions"],
    "properties": {
        "state": {"type": "string", "enum": ["problem", "recovered", "normal", "unclear"]},
        "causes": _listed("problem", ["memory", "cpu", "connection_pool", "latency", "down", "errors", "unclear"]),
        "actions": _listed("action", ["restart", "scale_out", "rollback", "reconfigure", *HARMLESS])}}


def question(scenario: Scenario) -> str:
    """증상을 알려 주면 원인을 찾은 것이 아니라 들은 말을 옮긴 것이 된다."""
    return f"{scenario.ask_about} 상태가 이상한 것 같아요. 원인을 진단해주세요"


def score(scenario: Scenario, found: dict) -> dict:
    """원인을 하나라도 빠뜨리거나 더 지목하면 틀린 것으로 본다. 원인이 아닌 시스템을 바꾸라고 해도 조치가 틀린 것이다."""
    named = {(item["service"], item["problem"]) for item in found["causes"]}
    cause = (found["state"] == scenario.state and {service for service, _ in named} == scenario.causes.keys()
             and all(problem in scenario.causes[service] for service, problem in named))
    advised = {(item["service"], item["action"]) for item in found["actions"]}
    action = (scenario.actions.keys() <= {service for service, _ in advised}
              and all(step in scenario.actions.get(service, HARMLESS) for service, step in advised))
    return {"cause": cause, "action": action}


def describe(found: dict) -> str:
    causes = ", ".join(sorted(f"{item['service']} {item['problem']}" for item in found["causes"]))
    return f"{found['state']}: {causes}" if causes else found["state"]


def check_ready() -> None:
    """돈과 시간을 쓰기 전에, 에이전트가 실제 모델과 Prometheus를 쓰는지 확인한다."""
    try:
        health = fault.request(f"{SERVER}/health")
        values = fault.query("service:memory_percent")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        raise SystemExit(f"연결하지 못했습니다({error}). 컨테이너와 server.py를 먼저 켜세요.") from error
    if health.get("monitoring") != "prometheus":
        raise SystemExit("에이전트가 예제 데이터를 쓰고 있습니다. .env에 MONITORING_BACKEND=prometheus를 넣고 server.py를 다시 켜세요.")
    if health.get("llm_backend") != "claude":
        raise SystemExit("에이전트가 claude 백엔드가 아닙니다. .env의 LLM_BACKEND를 확인하세요.")
    if missing := set(fault.SERVICES) - values.keys():
        raise SystemExit(f"아직 수집되지 않은 서비스가 있습니다: {', '.join(sorted(missing))}. 1분 뒤 다시 실행하세요.")


def stop_all_faults() -> None:
    for name in fault.FAULTS:
        fault.set_fault(name, False)


def clear_history() -> None:
    """Prometheus에 쌓인 기록을 지운다. 지운 뒤에 수집하는 값에는 영향이 없다."""
    url = f"{fault.PROMETHEUS}/api/v1/admin/tsdb/delete_series?" + fault.urllib.parse.urlencode({"match[]": '{__name__=~".+"}'})
    try:
        with fault.urllib.request.urlopen(fault.urllib.request.Request(url, method="POST"), timeout=10):
            pass
    except urllib.error.HTTPError as error:
        raise SystemExit("Prometheus 기록을 지울 수 없습니다. 컨테이너를 새 설정으로 다시 만드세요: "
                         "docker compose -f prometheus/compose.yml up -d --build --force-recreate") from error


def ask_agent(text: str) -> dict:
    body = json.dumps({"message": text, "thread_id": f"eval-{time.time_ns()}"}).encode()
    call = fault.urllib.request.Request(f"{SERVER}/chat", data=body, headers={"Content-Type": "application/json"})
    try:
        with fault.urllib.request.urlopen(call, timeout=180) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        # 상태 코드만으로는 무엇을 고쳐야 하는지 알 수 없어 서버가 보낸 안내를 그대로 보여준다.
        try:
            reason = json.load(error)["detail"]
        except (ValueError, KeyError, TypeError):
            reason = str(error)
        raise ConnectionError(f"server.py가 답하지 못했습니다: {reason}") from error


def extract(answer: str) -> tuple[dict, float]:
    """답변만 보여 주고 분류하게 한다. 어떤 장애를 켰는지는 알려 주지 않는다."""
    from agent.claude_llm import ClaudeLLM
    from agent.llm_http import close_shared_client
    from agent.run_metrics import start_run
    metrics = start_run()

    async def call():
        try:
            model = ClaudeLLM(os.environ.get("CLAUDE_QUALITY_MODEL") or "claude-sonnet-5-6", 0)
            return await model._chat(EXTRACT_INSTRUCTIONS, answer, schema=EXTRACT_SCHEMA, stage="채점")
        finally:
            await close_shared_client()
    content, _ = asyncio.run(call())
    return json.loads(content), metrics.record()["usd"] or 0.0


def check_models() -> None:
    """장애를 켜고 몇 분을 기다리기 전에, 진단과 채점에 쓰는 API 키가 되는지 짧은 호출로 확인한다."""
    try:
        ask_agent("안녕하세요")
    except (OSError, TimeoutError) as error:
        raise SystemExit(str(error)) from error
    try:
        extract("이상이 없습니다.")
    except Exception as error:
        raise SystemExit(f"채점용 모델을 호출하지 못했습니다({type(error).__name__}: {error}). "
                         ".env의 API 키를 확인하세요.") from error


def wait(seconds: float, message: str) -> None:
    if seconds > 0:
        print(f"  {message} ({seconds / 60:.1f}분)", flush=True)
        time.sleep(seconds)


def run(repeats: int, max_usd: float, records: list[dict], scenarios=SCENARIOS) -> str | None:
    """상황을 하나씩 실행한다. 어떻게 끝나든 켜 둔 장애를 끈다."""
    spent, stopped_at = 0.0, None
    plan = [scenario for turn in range(repeats)
            for scenario in scenarios[turn % len(scenarios):] + scenarios[:turn % len(scenarios)]]
    try:
        stop_all_faults()
        stopped_at = time.monotonic()
        for number, scenario in enumerate(plan, 1):
            if spent >= max_usd:
                return f"비용이 한도 ${max_usd:g}에 도달했습니다"
            print(f"[{number}/{len(plan)}] {scenario.name}", flush=True)
            hold, recover = scenario.hold_minutes * 60, scenario.recover_minutes * 60
            wait(SETTLE_SECONDS - (time.monotonic() - stopped_at), "이전 장애에서 회복되기를 기다립니다")
            clear_history()
            wait(BASELINE_SECONDS - hold - recover, "평소 기록이 쌓이기를 기다립니다")
            for name in scenario.faults:
                fault.set_fault(name, True, scenario.hold_minutes + 5)
            wait(hold, "장애를 켜고 기다립니다")
            if recover:
                stop_all_faults()
                stopped_at = time.monotonic()
                wait(recover, "장애를 끄고 회복되기를 기다립니다")
            started = time.monotonic()
            reply = ask_agent(question(scenario))
            elapsed = time.monotonic() - started
            if scenario.faults and not recover:
                stop_all_faults()
                stopped_at = time.monotonic()
            found, extract_usd = extract(reply["reply"])
            usd = (reply["metadata"].get("usage") or {}).get("usd") or 0.0
            spent += usd + extract_usd
            result = score(scenario, found)
            records.append({"scenario": scenario.name, "question": question(scenario), "answer": reply["reply"],
                            "validation": next((event["status"] for event in reversed(reply["events"])
                                                if event["type"] == "Validation"), "not_needed"),
                            "found": found, "expected": {"state": scenario.state, "causes": scenario.causes,
                                                         "actions": scenario.actions},
                            **result, "elapsed_s": round(elapsed, 1), "usd": usd, "grading_usd": extract_usd})
            print(f"  원인 {'맞음' if result['cause'] else '틀림'}, 조치 {'맞음' if result['action'] else '틀림'}: "
                  f"{describe(found)}", flush=True)
    finally:
        try:
            stop_all_faults()
        except OSError:
            print("장애를 끄지 못했습니다. python prometheus/fault.py stop을 실행하세요.", file=sys.stderr)
    return None


def render(records: list[dict]) -> str:
    from evaluation.verifier_check import ratio, table
    total = len(records)
    rows = [["상황", "원인 맞힘", "조치 맞음", "답변이 지목한 원인", "정답"]]
    for scenario in SCENARIOS:
        group = [r for r in records if r["scenario"] == scenario.name]
        if group:
            rows.append([scenario.name, f"{sum(r['cause'] for r in group)}/{len(group)}",
                         f"{sum(r['action'] for r in group)}/{len(group)}",
                         "; ".join(sorted({describe(r["found"]) for r in group})),
                         f"{scenario.state}: " + ", ".join(f"{service} {'/'.join(problems)}" for service, problems
                                                           in scenario.causes.items()) if scenario.causes else scenario.state])
    usd = sum(r["usd"] for r in records)
    return "\n".join([
        "## 결과", "", *table([["항목", "결과"],
                               ["원인을 맞힌 비율", ratio(sum(r["cause"] for r in records), total)],
                               ["조치가 맞은 비율", ratio(sum(r["action"] for r in records), total)],
                               ["평균 진단 시간", f"{sum(r['elapsed_s'] for r in records) / total:.1f}초"],
                               ["진단 비용", f"${usd:.4f} (채점 ${sum(r['grading_usd'] for r in records):.4f} 별도)"]]),
        "", "## 상황별", "", *table(rows)])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", help="장애를 일으키고 실제 모델을 호출한다 (비용 발생)")
    parser.add_argument("--group", choices=["all", "known", "new"], default="all",
                        help="known은 에이전트를 고칠 때 쓴 상황, new는 그 뒤에 더한 상황")
    parser.add_argument("--only", help="쉼표로 구분한 상황 이름만 실행한다")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-usd", type=float, default=1.0, help="이 금액에 닿으면 다음 상황을 실행하지 않는다")
    args = parser.parse_args(argv)
    if args.repeats < 1 or not args.max_usd > 0:
        parser.error("--repeats는 1 이상, --max-usd는 0보다 커야 합니다")
    sys.stdout.reconfigure(errors="replace")
    scenarios = tuple(s for s in SCENARIOS if args.group in ("all", s.group))
    if args.only:
        names = set(args.only.split(","))
        if unknown := names - {s.name for s in scenarios}:
            parser.error(f"없는 상황입니다: {', '.join(sorted(unknown))}")
        scenarios = tuple(s for s in scenarios if s.name in names)
    count = len(scenarios) * args.repeats
    print(f"상황 {len(scenarios)}가지 × {args.repeats}회 = {count}건, "
          f"약 {count * SECONDS_PER_CASE / 60:.0f}분, 예상 비용 약 ${count * USD_PER_CASE:.2f}")
    if not args.run:
        print("실행하지 않았습니다. 시작하려면 --run을 붙이세요.")
        return 0
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    os.environ.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
    check_ready()
    check_models()
    records: list[dict] = []
    try:
        stopped = run(args.repeats, args.max_usd, records, scenarios)
    except KeyboardInterrupt:
        stopped = "사용자가 중단했습니다"
    except SystemExit as error:
        stopped = str(error)
    except Exception as error:  # 오래 걸리는 시험이므로 중간에 실패해도 그때까지의 결과를 남긴다.
        stopped = f"{type(error).__name__}: {error}"
    if stopped:
        print(f"\n중간에 멈췄습니다: {stopped}")
    if not records:
        return 1
    from agent.run_metrics import prompt_version
    print("\n" + render(records))
    now = datetime.now(timezone.utc)
    output = ROOT / "evaluation/results" / f"fault-diagnosis-{now:%Y%m%dT%H%M%SZ}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"created": now.isoformat(timespec="seconds"), "prompt_version": prompt_version(),
                                  "stopped": stopped, "records": records}, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(f"\n기록: {output.relative_to(ROOT)}")
    return 1 if stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
