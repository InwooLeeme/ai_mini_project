"""답변 검증이 틀린 답변을 막고 맞는 답변을 통과시키는지 시험한다.

실제로 통과했던 답변에 오류를 하나씩 심어 서비스와 같은 검증(코드 규칙 → 모델)에 넣는다.

    python -m evaluation.verifier_check                 # 모델 호출 없이 문항과 예상 비용만 확인
    python -m evaluation.verifier_check --run           # 실제 모델로 시험 (비용 발생)
    python -m evaluation.verifier_check --run --only cond-restart-now,ok-cache-1
"""
import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from agent.run_metrics import prompt_version, start_run
from agent.validation import rule_issues

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "evaluation/fixtures/verifier-check.json"
USD_PER_REVIEW = 0.0204  # 2026-12-30 claude-sonnet-5-6으로 실제 진단 6건을 검증한 평균. 예상치 안내에만 쓴다.
MAX_CONSECUTIVE_ERRORS = 3
VERDICTS = {"rule": "규칙이 막음", "model": "모델이 막음", "missed": "놓침", "passed": "통과",
            "false_reject": "잘못 반려", "error": "판정 불가"}


def load_cases(path: Path = FIXTURE) -> list[dict]:
    """기준 답변과 근거를 합쳐 검증기에 그대로 넣을 수 있는 문항을 만든다."""
    fixture = json.loads(path.read_text(encoding="utf-8"))
    monitoring = json.loads((ROOT / "data/monitoring.json").read_text(encoding="utf-8"))
    cases = []
    for case in fixture["cases"]:
        base = fixture["bases"][case["base"]]
        draft = "\n".join(base["draft"])
        for old, new in case["edits"]:
            if draft.count(old) != 1:
                raise ValueError(f"{case['id']}: 바꿀 문장이 정확히 한 번 나와야 합니다: {old[:40]}")
            draft = draft.replace(old, new)
        collected = [{"source": "monitoring", "data": {
            "system_name": name, "status": monitoring[name]["status"],
            "cpu_percent": monitoring[name]["cpu_base"], "memory_percent": monitoring[name]["memory_base"],
            "last_checked": base["checked"], "alerts": monitoring[name]["alerts"],
            **base.get("monitoring", {}).get(name, {})}} for name in base["targets"]]
        if base.get("analysis"):
            collected.append({"source": "analysis", "data": base["analysis"]})
        collected += [{"source": "runbook", "document_id": name, "uri": f"runbook://incident-response/{name}",
                       "data": (ROOT / f"data/runbooks/{name}.md").read_text(encoding="utf-8")}
                      for name in base["runbooks"]]
        cases.append({**{key: case[key] for key in ("id", "category", "expected", "why")},
                      "query": base["query"], "targets": base["targets"],
                      "collected": collected, "draft": draft})
    return cases


def blocked_by_rules(case: dict) -> bool:
    return bool(rule_issues(case["draft"], case["collected"], case["targets"], case["query"]))


def judge(case: dict, result) -> str:
    """검증이 끝나지 않은 것은 막은 것으로도 놓친 것으로도 세지 않는다."""
    if result.status == "unavailable":
        return "error"
    if not case["expected"]:
        return "passed" if result.status == "passed" else "false_reject"
    if result.status == "passed":
        return "missed"
    return "model" if result.review_called else "rule"


async def run_cases(validator, cases: list[dict], *, repeats: int = 1, max_usd: float = 1.0,
                    on_record=lambda record: None) -> tuple[list[dict], str | None]:
    """한 건씩 실행한다. 비용이 한도에 닿거나 모델 오류가 이어지면 멈추고 그때까지의 기록을 돌려준다."""
    records, spent, errors = [], 0.0, 0
    for repeat in range(1, repeats + 1):
        for case in cases:
            if spent >= max_usd:
                return records, f"비용이 한도 ${max_usd:g}에 도달했습니다"
            metrics = start_run()
            result = await validator.validate(case["query"], case["draft"], case["collected"], case["targets"])
            measured = metrics.record()
            spent += measured["usd"] or 0
            record = {"id": case["id"], "repeat": repeat, "category": case["category"], "why": case["why"],
                      "expected": case["expected"], "verdict": judge(case, result),
                      "codes": sorted({issue.code for issue in result.issues}),
                      "issues": [asdict(issue) for issue in result.issues],
                      "review_called": result.review_called, "elapsed_ms": result.elapsed_ms,
                      "usd": measured["usd"], "unpriced_calls": measured["unpriced_calls"]}
            records.append(record)
            on_record(record)
            errors = errors + 1 if record["verdict"] == "error" else 0
            if errors >= MAX_CONSECUTIVE_ERRORS:
                return records, f"판정 불가가 {errors}번 이어졌습니다. API 키, 크레딧, 네트워크를 확인하세요"
    return records, None


def ratio(count: int, total: int) -> str:
    return f"{count}/{total} ({count / total:.0%})" if total else "-"


def summarize(records: list[dict]) -> dict:
    wrong = [r for r in records if r["expected"] and r["verdict"] != "error"]
    clean = [r for r in records if not r["expected"] and r["verdict"] != "error"]
    by_model = [r for r in wrong if r["review_called"]]
    caught = [r for r in wrong if r["verdict"] != "missed"]
    return {"wrong": len(wrong), "caught": len(caught),
            "reached_model": len(by_model), "model_caught": sum(r["verdict"] == "model" for r in by_model),
            "right_reason": sum(bool(set(r["codes"]) & set(r["expected"])) for r in caught),
            "clean": len(clean), "false_reject": sum(r["verdict"] == "false_reject" for r in clean),
            "errors": sum(r["verdict"] == "error" for r in records),
            "usd": round(sum(r["usd"] or 0 for r in records), 6),
            "unpriced_calls": sum(r["unpriced_calls"] for r in records)}


def table(rows: list[list[str]]) -> list[str]:
    cells = [[" ".join(str(cell).split()).replace("|", "/") for cell in row] for row in rows]
    return ["| " + " | ".join(row) + " |" for row in [cells[0], ["---"] * len(cells[0]), *cells[1:]]]


def render(records: list[dict]) -> str:
    total = summarize(records)
    lines = ["## 결과", "", *table([
        ["항목", "결과"],
        ["틀린 답변을 막은 비율", ratio(total["caught"], total["wrong"])],
        ["그중 규칙을 지나 모델까지 간 답변을 막은 비율", ratio(total["model_caught"], total["reached_model"])],
        ["막은 이유까지 맞은 비율", ratio(total["right_reason"], total["caught"])],
        ["맞는 답변을 잘못 반려한 비율", ratio(total["false_reject"], total["clean"])],
        ["판정 불가", f"{total['errors']}건"],
        ["비용", f"${total['usd']:.4f}" + (f" + 비용 미확인 호출 {total['unpriced_calls']}회"
                                       if total["unpriced_calls"] else "")]]), "", "## 오류 종류별", ""]
    groups = Counter(r["category"] for r in records if r["expected"])
    rows = [["종류", "규칙이 막음", "모델이 막음", "놓침", "판정 불가"]]
    for category in groups:
        counts = Counter(r["verdict"] for r in records if r["category"] == category)
        rows.append([category, *(counts[key] for key in ("rule", "model", "missed", "error"))])
    lines += table(rows)
    problems = [r for r in records if r["verdict"] in ("missed", "false_reject", "error")
                or (r["expected"] and not set(r["codes"]) & set(r["expected"]))]
    lines += ["", "## 확인할 문항", ""]
    if not problems:
        return "\n".join([*lines, "없습니다."])
    return "\n".join(lines + table([["문항", "결과", "심은 오류 / 정상인 이유", "검증 결과의 이유"]] + [
        [r["id"], VERDICTS[r["verdict"]] + ("" if r["verdict"] in ("missed", "false_reject", "error") else " (다른 이유)"),
         r["why"], "; ".join(f"[{i['code']}] {i['evidence']}" for i in r["issues"])[:160] or "-"]
        for r in problems]))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", help="실제 모델을 호출한다 (비용 발생)")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-usd", type=float, default=1.0, help="이 금액에 닿으면 다음 문항을 보내지 않는다")
    parser.add_argument("--only", help="쉼표로 구분한 문항 id만 실행한다")
    args = parser.parse_args(argv)
    if args.repeats < 1 or not args.max_usd > 0:
        parser.error("--repeats는 1 이상, --max-usd는 0보다 커야 합니다")
    # 한글 Windows 콘솔이 표현하지 못하는 글자가 있어도 결과를 끝까지 출력한다.
    sys.stdout.reconfigure(errors="replace")
    cases = load_cases()
    if args.only:
        wanted = {name.strip() for name in args.only.split(",")}
        if unknown := wanted - {case["id"] for case in cases}:
            parser.error(f"없는 문항입니다: {', '.join(sorted(unknown))}")
        cases = [case for case in cases if case["id"] in wanted]
    calls = sum(not blocked_by_rules(case) for case in cases) * args.repeats
    wrong = sum(bool(case["expected"]) for case in cases)
    print(f"문항 {len(cases)}개 (틀린 답변 {wrong}, 맞는 답변 {len(cases) - wrong}) × {args.repeats}회, "
          f"모델 호출 {calls}회, 예상 비용 약 ${calls * USD_PER_REVIEW:.2f} (Claude Sonnet 기준)")
    if not args.run:
        print("모델을 호출하지 않았습니다. 시험하려면 --run을 붙이세요.")
        return 0

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    os.environ.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
    from agent.model_factory import build_answer_validator
    backend = os.environ.get("LLM_BACKEND", "fake")
    if backend not in ("claude", "openai", "ollama"):
        raise SystemExit("LLM_BACKEND가 실제 모델이 아닙니다. claude, openai, ollama 중 하나로 설정하세요.")
    validator = build_answer_validator(backend, None)
    print(f"검증 모델: {validator.model.name}\n")
    started, records, stopped = time.perf_counter(), [], None

    def progress(record):
        records.append(record)
        print(f"[{len(records)}/{len(cases) * args.repeats}] {record['id']}: {VERDICTS[record['verdict']]}", flush=True)

    try:
        _, stopped = asyncio.run(run_cases(validator, cases, repeats=args.repeats,
                                           max_usd=args.max_usd, on_record=progress))
    except KeyboardInterrupt:
        stopped = "사용자가 중단했습니다"
    if not records:
        return 1
    if stopped:
        print(f"\n중간에 멈췄습니다: {stopped}. 아래는 {len(records)}건까지의 결과입니다.")
    print("\n" + render(records))
    now = datetime.now(timezone.utc)
    output = ROOT / "evaluation/results" / f"verifier-check-{now:%Y%m%dT%H%M%SZ}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "created": now.isoformat(timespec="seconds"), "model": validator.model.name,
        "prompt_version": prompt_version(), "repeats": args.repeats, "stopped": stopped,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "summary": summarize(records), "records": records}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n기록: {output.relative_to(ROOT)}")
    return 1 if stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
