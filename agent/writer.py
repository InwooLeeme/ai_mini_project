"""Writer의 공통 프롬프트를 구성한다. 전송·스트리밍은 공급자 어댑터가 담당한다."""
from .untrusted import UNTRUSTED_NOTICE, fence


def display_time(value: str | None) -> str:
    """'2026-12-30T12:04:20.006873'을 '2026-12-30 12:04:20'으로 줄인다. 조회한 초까지만 의미가 있다."""
    return value.replace("T", " ")[:19] if value else "미확인"


def usage_text(data: dict) -> str:
    """응답이 없는 시스템의 0.0%는 측정값이 아니므로 수치로 전달하지 않는다."""
    if data["status"] in ("down", "unknown"):
        return "CPU·메모리 수치 없음"
    return f"CPU {data['cpu_percent']}%, 메모리 {data['memory_percent']}%"


METRIC_NAMES = {"cpu_percent": ("CPU", "%"), "memory_percent": ("메모리", "%"),
                "latency_p95_seconds": ("p95 지연", "초")}


def recovered(item: dict) -> bool:
    """최근 15분 안에 기준을 넘었다가 지금은 내려온 지표."""
    return not item["above_threshold_minutes"] and bool(item.get("last_exceeded_minutes_ago"))


def history_text(data: dict) -> str:
    """수집 기록 요약을 문장으로 바꾼다. 기록이 없는 예제 데이터는 빈 문자열이다."""
    parts = []
    for item in data.get("history", []):
        name, unit = METRIC_NAMES[item["metric"]]
        past = item.get("five_minutes_ago")
        text = f"{name} {'5분 전 기록 없음' if past is None else f'5분 전 {past}{unit}'} → 현재 {item['current']}{unit}"
        if item["above_threshold_minutes"]:
            text += (f", 기준 {item['threshold']}{unit} 초과가 {item['above_threshold_minutes']}분"
                     f"{' 이상' if item.get('since_window_start') else ''} 이어짐")
        elif recovered(item):
            text += (f", {item['last_exceeded_minutes_ago']}분 전까지 기준 {item['threshold']}{unit} 초과"
                     f"(최근 15분 최고 {item['peak']}{unit})")
        parts.append(text)
    return "; ".join(parts)


def dependency_text(item: dict) -> str:
    """호출하는 서비스 하나의 상태를 문장으로 바꾼다."""
    def seconds(value):
        return "기록 없음" if value is None else f"{value}초"
    return (f"{item['system_name']}(상태={item['status']}): 이 서비스를 호출하고 기다린 시간 p95 "
            f"{seconds(item.get('call_p95_seconds'))}, 자체 처리 시간 p95 {seconds(item.get('latency_p95_seconds'))}, "
            f"{usage_text(item)}, 알림 {len(item['alerts'])}건 {item['alerts']}")


def build_writer_prompt(query: str, collected: list[dict], feedback: str | None) -> tuple[str, str]:
    """근거의 순서와 표현을 보존하고 입력을 변경하지 않는 순수 함수다."""
    system = ("당신은 장애 대응 중인 운영자에게 답하는 ICT 운영 보고 작성자다. 수집된 사실만 사용해 "
              "한국어로 답하고, 수치는 수집된 값을 그대로 인용하라.\n"
              "아래 형식을 지켜라.\n"
              "**결론:** 질문에 대한 판단과 가장 먼저 할 일을 한두 문장으로 쓴다. 가능 여부를 물었으면 그 답부터 쓴다.\n"
              "1) **지금 할 일** 급한 순서로 최대 3개. 조치에 조건이 있으면 조건과 임계값을 함께 쓴다.\n"
              "2) **근거** 시스템마다 현재 수치와 알림을 한두 문장으로 쓴다.\n"
              "3) **미확인** 결론을 바꿀 수 있는 것만 최대 3개.\n"
              "시스템이 하나면 전체 500자 안팎으로 쓰고, 시스템이 늘면 근거만 늘려라. "
              "같은 내용을 두 번 쓰지 말고, 정상화 후 작업처럼 지금 필요 없는 절차는 빼라. "
              "분량을 줄이려고 조건·임계값·미확인 표시를 빼지는 마라. "
              "이전 질문이 함께 주어지면 이번 질문에 답하고, 상태 설명은 답에 필요한 수치만 써라. "
              "런북이나 절차 자체를 보여 달라는 요청이면 개수·분량 제한 없이 모든 단계를 원문 순서대로 써라.\n")
    facts = []
    for c in collected:
        if c["source"] == "monitoring":
            d = c["data"]
            facts.append(f"- 모니터링 {d['system_name']}: 상태={d['status']}, "
                         f"{usage_text(d)}, "
                         f"조회 시각={display_time(d.get('last_checked'))}, 알림 {len(d['alerts'])}건 {d['alerts']}"
                         + (f"\n  최근 기록: {history_text(d)}" if d.get("history") else "")
                         + "".join(f"\n  호출하는 서비스 {dependency_text(item)}" for item in d.get("dependencies", [])))
        elif c["source"] == "runbook":
            facts.append(f"- runbook 참고 절차 (실행 결과 아님), 출처: {c.get('uri', '(기존 문서)')}\n{c['data'].strip()}")
        elif c["source"] == "analysis":
            facts.append(f"- 패턴 분석: {c['data'].strip()}")
    if collected and not any(c["source"] == "runbook" for c in collected):
        facts.append("- runbook: 맞는 절차를 찾지 못함")
    system += ("런북을 사용한 조치에는 제공된 출처 URI를 표시하라. 같은 출처는 한 번만 표시한다. "
               "조치 실행 도구가 없으므로 재시작·증설·설정 변경을 실행했다고 쓰지 마라. "
               "실행하지 않았다는 안내도 묻지 않았으면 쓰지 마라. "
               "런북은 해야 할 점검·조치의 지침이며 수행 기록이 아니다. "
               "DNS·방화벽·보안그룹·헬스체크·배포 이력·로그의 실제 점검 결과가 없으면 "
               "'점검했습니다', '변경 사항이 없었습니다'처럼 수행이나 결과를 만들어 쓰지 마라. "
               "대신 '변경 여부는 미확인입니다. 점검이 필요합니다'라고 안내하라. "
               "실제 모니터링 값·알림과 읽은 런북 내용은 해당 출처 범위 안에서 확인했다고 쓸 수 있다. "
               "알림 임계값과 런북 조치 임계값은 다른 기준이므로 구분하라. "
               "현재 관측·알림·가설·미확인을 구분하고, 단일 수치로 지속을 단정하지 마라. "
               "지속 조건이 있는 조치에는 현재 지속 여부의 확인/미확인을 먼저 명시하라. "
               "관측에 '최근 기록'이 있으면 그 지속 시간과 변화로 지속 여부와 추세를 판단하고, 확인한 것을 미확인이라고 쓰지 마라. "
               "관측에 '호출하는 서비스'가 있으면 그 서비스를 기다린 시간과 상태를 대상 시스템의 이상과 비교하라. "
               "대상의 지연 대부분이 그 서비스를 기다린 시간이고 그 서비스 자체도 느리면, 결론에서 그 서비스를 유력한 원인으로 지목하고 "
               "먼저 확인하게 하라. 그 서비스가 응답하지 않는(down) 상태이고 대상에 오류나 지연이 있을 때도 같다. 직접 확인하기 전에는 확정이라고 쓰지 마라. 관련이 없으면 언급하지 마라. "
               "맞는 runbook을 찾지 못했으면 관측만으로 유력한 원인과 확인할 곳을 답하라. 재시작·증설·롤백·설정 변경은 "
               "근거가 되는 절차가 없으므로 지금 하라고 권하지 말고, 맞는 런북이 없다는 점을 미확인에 한 번 써라. "
               "런북이 지속을 조건으로 둔 조치는 지속 시간이 1분 미만이면 지속으로 보지 말고 재조회를 안내하라. "
               "지속 조건이 없는 조치는 현재 수치가 기준을 충족하면 지속 시간과 관계없이 안내하라. "
               "제보와 현재 관측이 다르면 발생 시각과 해당 구간 확인을 안내하라. "
               "각 문서의 조건과 임계값을 보존하고, 여러 문서의 서로 다른 절차를 임의로 섞지 마라."
               " 알림이 보고한 추세·기간·위험 신호는 '<시스템명>의 모니터링 알림에 따르면'으로 출처를 밝혀라. "
               "같은 시스템의 알림은 한 문장으로 묶고, 출처를 밝힌 내용을 다른 항목에서 반복하지 마라. "
               "재작성 시에도 수정할 주장과 관련된 원문 알림의 시스템·지표·기간·위험 신호를 보존하라. "
               "피드백이 근거가 없다고 하더라도 원문에 해당 알림이 있으면, 삭제하거나 단순히 확인이 필요하다고 바꾸지 말고 알림 출처를 밝혀 서술하라. "
               "알림 보고와 직접 시계열을 검증한 사실은 구분하고, 다른 시스템·지표로 추세를 옮기거나 알림만으로 조치 조건 충족을 단정하지 마라.")
    system += UNTRUSTED_NOTICE
    user = f"## 사용자 요청\n{query}\n\n## 관측 결과와 참고 자료 (런북·분석은 실행 기록이 아님)\n" + fence("\n".join(facts))
    if feedback:
        user += f"\n\n## 이전 초안에 대한 검증 반려 사유 (반드시 반영)\n{feedback}"
    return system, user
