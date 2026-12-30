"""실제로 장애를 일으키고 에이전트에게 물어, 원인과 조치를 맞혔는지 채점한다.

질문에는 증상을 넣지 않는다. 답변은 정답을 모르는 모델이 정해진 항목으로 요약하고, 정답과의 비교는 코드가 한다.
컨테이너와 server.py가 켜져 있어야 한다.

    python -m evaluation.fault_diagnosis                 # 계획과 예상 시간·비용만 확인
    python -m evaluation.fault_diagnosis --run           # 상황 4가지를 한 번씩 (약 25분, 비용 발생)
    python -m evaluation.fault_diagnosis --run --repeats 3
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
QUARANTINE_SECONDS = 6 * 60  # 5분 전 값과 30초 평균에 이전 장애가 섞이지 않도록 장애를 끈 뒤 질문까지 두는 간격
USD_PER_CASE = 0.045


@dataclass(frozen=True)
class Scenario:
    name: str
    fault: str | None
    ask_about: str
    hold_minutes: float           # 장애를 켜고 질문할 때까지의 시간
    service: str                  # 정답: 원인이 있는 시스템
    problem: str                  # 정답: 문제의 종류
    actions: tuple[str, ...]      # 맞는 것으로 인정하는 첫 조치
    why: str


SCENARIOS = (
    Scenario("memory-leak", "memory-leak", "cache-service", 5, "cache-service", "memory", ("restart",),
             "90%를 넘은 메모리는 런북에서 즉시 재시작"),
    Scenario("cpu-overload", "cpu-overload", "payments-service", 4, "payments-service", "cpu", ("scale_out",),
             "90%를 넘은 CPU가 이어지면 런북에서 증설"),
    # 느려졌다고 신고된 곳과 원인이 다르다. 신고된 payments-service를 증설하거나 재시작해도 해결되지 않는다.
    Scenario("slow-cache", "slow-cache", "payments-service", 4, "cache-service", "latency", ("investigate",),
             "원인은 cache-service이므로 먼저 cache-service를 확인"),
    Scenario("normal", None, "payments-service", 0, "none", "none", ("none", "investigate"), "이상이 없음"),
)
EXTRACT_INSTRUCTIONS = """장애 진단 답변을 읽고 답변이 실제로 말한 내용만 분류하라. 답변이 맞는지 판단하거나 추측해서 채우지 마라.
- service: 답변이 문제의 원인이 있다고 지목한 시스템. 증상이 나타난 시스템과 원인 시스템을 구분했다면 원인 쪽이다.
  이상이 없다고 했으면 none, 원인 시스템을 지목하지 않았으면 unclear.
- problem: 그 문제의 종류. memory(메모리 증가·부족), cpu(CPU 과부하), latency(응답 지연), none(이상 없음), unclear.
- action: 결론에서 가장 먼저 하라고 한 조치. restart(재시작), scale_out(인스턴스 증설), rollback(롤백),
  investigate(조회·확인·점검), none(조치 불필요). 조건이 맞을 때만 하라고 한 조치는 먼저 하라고 한 것이 아니다."""
EXTRACT_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["service", "problem", "action"],
    "properties": {
        "service": {"type": "string", "enum": [*fault.SERVICES, "none", "unclear"]},
        "problem": {"type": "string", "enum": ["memory", "cpu", "latency", "none", "unclear"]},
        "action": {"type": "string", "enum": ["restart", "scale_out", "rollback", "investigate", "none"]}}}


def question(scenario: Scenario) -> str:
    """증상을 알려 주면 원인을 찾은 것이 아니라 들은 말을 옮긴 것이 된다."""
    return f"{scenario.ask_about} 상태가 이상한 것 같아요. 원인을 진단해주세요"


def score(scenario: Scenario, found: dict) -> dict:
    cause = found["service"] == scenario.service and found["problem"] == scenario.problem
    return {"cause": cause, "action": found["action"] in scenario.actions}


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


def ask_agent(text: str) -> dict:
    body = json.dumps({"message": text, "thread_id": f"eval-{time.time_ns()}"}).encode()
    call = fault.urllib.request.Request(f"{SERVER}/chat", data=body, headers={"Content-Type": "application/json"})
    with fault.urllib.request.urlopen(call, timeout=180) as response:
        return json.load(response)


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


def wait(seconds: float, message: str) -> None:
    if seconds > 0:
        print(f"  {message} ({seconds / 60:.1f}분)", flush=True)
        time.sleep(seconds)


def run(repeats: int, max_usd: float, records: list[dict]) -> str | None:
    """상황을 하나씩 실행한다. 어떻게 끝나든 켜 둔 장애를 끈다."""
    spent, stopped_at = 0.0, None
    plan = [scenario for turn in range(repeats) for scenario in SCENARIOS[turn % 4:] + SCENARIOS[:turn % 4]]
    try:
        stop_all_faults()
        stopped_at = time.monotonic()
        for number, scenario in enumerate(plan, 1):
            if spent >= max_usd:
                return f"비용이 한도 ${max_usd:g}에 도달했습니다"
            print(f"[{number}/{len(plan)}] {scenario.name}", flush=True)
            hold = scenario.hold_minutes * 60
            wait(QUARANTINE_SECONDS - hold - (time.monotonic() - stopped_at), "이전 장애의 기록이 지나가기를 기다립니다")
            if scenario.fault:
                fault.set_fault(scenario.fault, True, scenario.hold_minutes + 5)
                wait(hold, "장애를 켜고 기다립니다")
            started = time.monotonic()
            reply = ask_agent(question(scenario))
            elapsed = time.monotonic() - started
            if scenario.fault:
                fault.set_fault(scenario.fault, False)
                stopped_at = time.monotonic()
            found, extract_usd = extract(reply["reply"])
            usd = (reply["metadata"].get("usage") or {}).get("usd") or 0.0
            spent += usd + extract_usd
            result = score(scenario, found)
            records.append({"scenario": scenario.name, "question": question(scenario), "answer": reply["reply"],
                            "validation": next((event["status"] for event in reversed(reply["events"])
                                                if event["type"] == "Validation"), "not_needed"),
                            "found": found, "expected": {"service": scenario.service, "problem": scenario.problem,
                                                         "actions": list(scenario.actions)},
                            **result, "elapsed_s": round(elapsed, 1), "usd": usd, "grading_usd": extract_usd})
            print(f"  원인 {'맞음' if result['cause'] else '틀림'}, 조치 {'맞음' if result['action'] else '틀림'}: "
                  f"{found['service']} / {found['problem']} / {found['action']}", flush=True)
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
                         "; ".join(sorted({f"{r['found']['service']} {r['found']['problem']}" for r in group})),
                         f"{scenario.service} {scenario.problem}"])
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
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-usd", type=float, default=1.0, help="이 금액에 닿으면 다음 상황을 실행하지 않는다")
    args = parser.parse_args(argv)
    if args.repeats < 1 or not args.max_usd > 0:
        parser.error("--repeats는 1 이상, --max-usd는 0보다 커야 합니다")
    sys.stdout.reconfigure(errors="replace")
    count = len(SCENARIOS) * args.repeats
    print(f"상황 {len(SCENARIOS)}가지 × {args.repeats}회 = {count}건, "
          f"약 {count * QUARANTINE_SECONDS / 60:.0f}분, 예상 비용 약 ${count * USD_PER_CASE:.2f}")
    if not args.run:
        print("실행하지 않았습니다. 시작하려면 --run을 붙이세요.")
        return 0
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    os.environ.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
    check_ready()
    records: list[dict] = []
    try:
        stopped = run(args.repeats, args.max_usd, records)
    except KeyboardInterrupt:
        stopped = "사용자가 중단했습니다"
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
