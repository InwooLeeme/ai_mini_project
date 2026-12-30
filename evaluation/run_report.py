"""session.db에 쌓인 요청 기록으로 비용·시간·반려 사유를 요약한다. 모델은 호출하지 않는다.

    python -m evaluation.run_report            # 전체
    python -m evaluation.run_report --limit 20 # 최근 20건
"""
import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parents[1] / "session.db"
STATUS = {"passed": "검증 통과", "limited": "제한된 답변", "answered": "진단 외 응답",
          "cancelled": "중단", "failed": "실패"}


def load_runs(db_path: Path, limit: int | None = None) -> list[dict]:
    """읽기 전용으로 열어 실행 중인 서버의 기록을 건드리지 않는다."""
    if not db_path.is_file():
        raise SystemExit(f"기록이 없습니다: {db_path}")
    connection = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT created, query, status, prompt_version, metrics FROM runs"
            " ORDER BY rowid DESC LIMIT ?", (-1 if limit is None else limit,)).fetchall()
    except sqlite3.OperationalError as error:
        raise SystemExit("요청 기록이 아직 없습니다. 서버를 새 버전으로 다시 켜고 질문해 주세요.") from error
    finally:
        connection.close()
    return [{"created": c, "query": q, "status": s, "prompt_version": v, **json.loads(m)}
            for c, q, s, v, m in reversed(rows)]


def average(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def show(value, pattern):
    return "-" if value is None else pattern.format(value)


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(row) + " |" for row in [header, ["---"] * len(header), *rows]]


def render(runs: list[dict]) -> str:
    if not runs:
        return "요청 기록이 없습니다."
    lines = ["## 요청별 기록", ""]
    lines += table(["시각", "질문", "결과", "지시 버전", "시간", "비용", "모델 호출", "작성 횟수"], [
        [run["created"][5:16].replace("T", " "), " ".join(run["query"].split()).replace("|", "/")[:30],
         STATUS.get(run["status"], run["status"]), run["prompt_version"],
         show(run["elapsed_ms"] / 1000, "{:.1f}초"),
         show(run["usd"], "${:.4f}") + ("+?" if run["unpriced_calls"] else ""),
         str(len(run["calls"])), str(sum(call["stage"] == "작성" for call in run["calls"]))] for run in runs])

    # 중단·실패는 끝까지 실행한 요청과 시간·비용을 비교할 수 없다.
    diagnosed = [run for run in runs if run["status"] in ("passed", "limited")
                 and any(call["stage"] == "작성" for call in run["calls"])]
    versions = defaultdict(list)
    for run in diagnosed:
        versions[run["prompt_version"]].append(run)
    lines += ["", "## 지시 버전별 비교 (답변을 작성한 진단만)", ""]
    lines += table(["지시 버전", "진단 수", "첫 작성 통과", "평균 시간", "평균 비용", "통과 1건당 비용", "평균 출력 토큰"], [
        [version, str(len(group)),
         f"{sum(run['status'] == 'passed' and not run['rejections'] for run in group)}/{len(group)}",
         show(average(run["elapsed_ms"] / 1000 for run in group), "{:.1f}초"),
         show(average(run["usd"] for run in group), "${:.4f}"),
         show(cost_per_pass(group), "${:.4f}"),
         show(average(call["output_tokens"] for run in group for call in run["calls"]
                      if call["stage"] == "작성"), "{:.0f}")]
        for version, group in versions.items()])

    stages = defaultdict(list)
    for run in diagnosed:
        for call in run["calls"]:
            stages[call["stage"]].append(call)
    lines += ["", "## 단계별 평균 (호출 1회)", ""]
    lines += table(["단계", "호출 수", "시간", "첫 글자", "입력 토큰", "출력 토큰", "비용", "실패"], [
        [stage, str(len(calls)), show(average(call["elapsed_ms"] / 1000 for call in calls), "{:.1f}초"),
         show(average(call["first_token_ms"] and call["first_token_ms"] / 1000 for call in calls), "{:.1f}초"),
         show(average(call["input_tokens"] for call in calls), "{:.0f}"),
         show(average(call["output_tokens"] for call in calls), "{:.0f}"),
         show(average(call["usd"] for call in calls), "${:.4f}"),
         str(sum(call["status"] != "ok" for call in calls))] for stage, calls in stages.items()])

    reasons = Counter(item["code"] for run in runs for item in run["rejections"])
    lines += ["", "## 반려 사유", ""]
    if reasons:
        examples = {item["code"]: item["reason"] for run in runs for item in run["rejections"]}
        lines += table(["사유", "횟수", "최근 예"], [
            [code, str(count), " ".join(examples[code].split()).replace("|", "/")[:60]]
            for code, count in reasons.most_common()])
    else:
        lines.append("반려된 답변이 없습니다.")
    return "\n".join(lines)


def cost_per_pass(runs: list[dict]) -> float | None:
    """실패에 쓴 비용까지 통과한 답변이 나눠 가진다. 비용을 모르는 호출이 있으면 계산하지 않는다."""
    passed = sum(run["status"] == "passed" for run in runs)
    if not passed or any(run["usd"] is None or run["unpriced_calls"] for run in runs):
        return None
    return sum(run["usd"] for run in runs) / passed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    # 한글 Windows 콘솔이 표현하지 못하는 글자가 질문에 있어도 리포트를 끝까지 출력한다.
    sys.stdout.reconfigure(errors="replace")
    print(render(load_runs(args.db, args.limit)))


if __name__ == "__main__":
    main()
