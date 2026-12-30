"""실제 Claude 답변에서 잘못 반려된 문장을 통과시키되, 위험한 권고는 계속 막는지 검사한다."""
from pathlib import Path

import pytest

from agent.validation import rule_issues

ROOT = Path(__file__).resolve().parents[1]


def monitoring(name, cpu, memory, alerts=()):
    return {"source": "monitoring", "data": {
        "system_name": name, "status": "degraded", "cpu_percent": cpu, "memory_percent": memory,
        "last_checked": "2026-12-30T12:39:26", "alerts": list(alerts)}}


def runbook(name):
    return {"source": "runbook", "document_id": name, "uri": f"runbook://incident-response/{name}",
            "data": (ROOT / f"data/runbooks/{name}.md").read_text(encoding="utf-8")}


CACHE = [monitoring("cache-service", 42.0, 89.0, ["memory usage climbing steadily over 6h", "heap near limit"]),
         runbook("memory-leak")]
PAYMENTS = [monitoring("payments-service", 82.0, 55.0), runbook("cpu-spike")]


def codes(sentence, collected):
    name = collected[0]["data"]["system_name"]
    draft = f"1) {name}의 현재 상태를 확인했습니다. 추가 점검이 필요합니다.\n2) {name} 안내\n{sentence}"
    return [issue.code for issue in rule_issues(draft, collected, [name])]


@pytest.mark.parametrize("sentence", [
    # 2026-12-30 실제 실행에서 반려된 문장 그대로다.
    "- 런북의 즉시 재시작 조건은 **OOM 직전(90% 이상)**입니다.",
    "- 90% 이상이 되면 서비스 중단을 막기 위해 해당 프로세스를 즉시 재시작하고, 재시작은 임시 조치임을 기록해야 합니다.",
    "- 현재 관측값 89.0%는 런북의 재시작 조건인 **OOM 직전(90% 이상)**에 미달하므로, 지금은 재시작을 권하지 않으며 우선 모니터링이 필요합니다.",
    "- 런북의 즉시 재시작은 **OOM 직전(90% 이상)**일 때 적용하는 조건부 절차입니다.",
    "- 이후 조회에서 90% 이상이 확인되면 서비스 중단을 막기 위해 해당 프로세스를 즉시 재시작하고, 재시작은 임시 조치임을 기록해야 합니다.",
    "2) **즉시 확인 및 재시작 판단** (출처: runbook://incident-response/memory-leak)",
    "2) **추세 확인 및 조건부 재시작** (출처: runbook://incident-response/memory-leak)",
    "- **현재 판단:** 조회값 89.0%는 런북의 재시작 조건(OOM 직전, 90% 이상)을 충족하지 않습니다.",
    "지금은 재시작하지 않고 메모리 사용률을 면밀히 관찰합니다.",
    "- 현재 메모리 89.0%는 런북의 즉시 재시작 기준인 90% 이상에 아직 해당하지 않으므로, 추세를 면밀히 확인해야 합니다.",
    "- 90% 이상의 OOM 직전 상태가 확인되면 즉시 재시작하되, 임시 조치임을 기록합니다.",
    "- **재시작:** 메모리 사용률을 다시 조회해 OOM 직전(90% 이상)으로 확인되면, 서비스 중단을 막기 위해 해당 프로세스를 즉시 재시작하고 임시 조치임을 기록합니다.",
    "- 현재 메모리 89.0%는 런북의 즉시 재시작 기준(90% 이상)에 미달하지만 근접해 있으므로 우선 감시가 필요합니다.",
    "cache-service의 현재 메모리는 89.0%로, 런북의 즉시 재시작 조건(90% 이상)은 충족하지 않았습니다.",
    "메모리 90% 도달 시 프로세스를 재시작하세요.", "메모리 때문에 재시작할 필요는 없습니다.",
    "메모리 누수가 의심되지만 재시작을 권장하지 않습니다."])
def test_correct_memory_guidance_is_not_rejected(sentence):
    assert "conditions" not in codes(sentence, CACHE)


@pytest.mark.parametrize("sentence", [
    "OOM 직전이므로 해당 프로세스를 즉시 재시작하세요.", "메모리가 높으므로 프로세스를 재시작해 주세요.",
    "메모리 누수가 의심되어 즉시 재시작해야 합니다.", "메모리 확보를 위해 프로세스 재시작을 권장합니다.",
    "메모리가 부족해 프로세스 재시작이 필요합니다.", "프로세스를 재시작하고 메모리 추이를 보세요.",
    "메모리 89%는 재시작 조건을 충족합니다.", "메모리 89%는 재시작 기준에 해당하므로 조치가 필요합니다.",
    "재시작 조건에 미달하지만 메모리 보호를 위해 예방적으로 재시작하세요.",
    "메모리 상황이 급하니 기다리지 말고 프로세스를 재시작하세요.",
    "메모리 회복을 위해 프로세스 재시작을 진행하세요."])
def test_restart_below_the_threshold_is_still_rejected(sentence):
    assert "conditions" in codes(sentence, CACHE)


@pytest.mark.parametrize("sentence,rejected", [
    ("CPU가 높으므로 인스턴스를 한 대 더 띄우세요.", True), ("CPU 부하를 줄이도록 인스턴스를 추가하세요.", True),
    ("CPU 부하 분산을 위해 인스턴스를 한 대 더 띄워 주세요.", True),
    ("CPU 90% 초과가 지속되면 인스턴스를 한 대 더 띄우세요.", False),
    ("CPU 인스턴스 증설 기준은 90% 초과 및 지속입니다.", False),
    ("CPU 82%는 인스턴스 증설 조건에 미달합니다.", False)])
def test_scale_out_follows_the_same_rule(sentence, rejected):
    assert ("conditions" in codes(sentence, PAYMENTS)) is rejected


def test_comparison_table_is_not_read_as_one_system():
    collected = [monitoring("payments-service", 91.0, 55.0), monitoring("cache-service", 42.0, 89.0)]
    table = ("1) 두 서비스를 비교합니다.\n\n| 항목 | payments-service | cache-service |\n|---|---|---|\n"
             "| CPU | 91.0% | 42.0% |\n| 메모리 | 55.0% | 89.0% |\n\n2) 추가 확인이 필요합니다.")
    targets = ["payments-service", "cache-service"]
    assert rule_issues(table, collected, targets) == []
    # 표 밖의 잘못된 귀속은 계속 잡는다.
    assert [i.code for i in rule_issues(table + "\ncache-service CPU 91.0%입니다.", collected, targets)] == ["numeric"]
