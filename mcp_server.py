"""모니터링 수치와 런북을 제공하는 MCP 서버.

server.py가 시작할 때 이 파일을 하위 프로세스(stdio)로 한 번 띄우고 종료할 때까지 재사용한다.

- Tool     get_monitoring_status: 시스템의 현재 수치와 알림 조회 (예제 파일 또는 Prometheus)
- Resource runbook://incident-response/{incident_type}: 대응 절차 문서
- Prompt   incident_analysis_prompt: 표준 진단 절차
"""
from pathlib import Path

from fastmcp import FastMCP
from pydantic import BaseModel, Field

from agent.monitoring import fetch_status

mcp = FastMCP(name="incident-response-ops")

DATA_DIR = Path(__file__).parent / "data"


class SystemStatus(BaseModel):
    system_name: str = Field(description="시스템 이름")
    status: str = Field(description="상태: healthy / degraded / down / unknown")
    cpu_percent: float = Field(description="CPU 사용률 (%)")
    memory_percent: float = Field(description="메모리 사용률 (%)")
    last_checked: str = Field(description="마지막 체크 시각 (ISO 8601)")
    alerts: list[str] = Field(default_factory=list, description="활성 알림 목록")
    history: list[dict] = Field(default_factory=list, description="최근 기록 요약: 5분 전 값, 기준 초과 지속 시간, 최고값")
    dependencies: list[dict] = Field(default_factory=list, description="호출하는 서비스의 상태와 응답 시간")


@mcp.tool()
async def get_monitoring_status(system_name: str) -> SystemStatus:
    """시스템의 현재 상태, CPU·메모리 사용률, 활성 알림을 조회합니다."""
    return SystemStatus(**await fetch_status(system_name))


@mcp.resource("runbook://incident-response/{incident_type}")
def get_incident_runbook(incident_type: str) -> str:
    """특정 incident 유형의 runbook(정적 문서)을 반환합니다."""
    runbook_path = DATA_DIR / "runbooks" / f"{incident_type}.md"
    if not runbook_path.exists():
        return f"# Runbook Not Found\n\nNo runbook for incident type: {incident_type}"
    return runbook_path.read_text(encoding="utf-8")


@mcp.prompt()
def incident_analysis_prompt(system_name: str, symptom: str) -> str:
    """장애 진단 표준 절차 프롬프트 — planning 노드가 계획을 세울 때 이 절차를 따른다."""
    return f"""다음 장애에 대해 표준 진단 절차를 수행하세요.

## 장애 정보
- 시스템: {system_name}
- 증상: {symptom}

## 진단 절차 (반드시 순서대로 수행)
1. get_monitoring_status Tool로 관련 시스템의 현재 상태를 조회하세요.
2. 증상에 해당하는 runbook(runbook://incident-response/...)을 확인하세요.
3. 위 정보를 종합해 가능한 원인과 권장 조치를 제시하세요.
"""


if __name__ == "__main__":
    try:
        mcp.run(show_banner=False)
    except TypeError:   # 구버전 fastmcp 호환
        mcp.run()
