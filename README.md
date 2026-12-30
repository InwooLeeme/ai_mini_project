# Incident Response Agent

[![tests](https://github.com/InwooLeeme/ai_mini_project/actions/workflows/tests.yml/badge.svg)](https://github.com/InwooLeeme/ai_mini_project/actions/workflows/tests.yml)

"cache-service 메모리가 계속 오르고 있어요"라고 물으면 **모니터링 수치와 대응 문서(런북)를 찾아 근거가 있는 진단만 답하는** 장애 대응 에이전트입니다.

장애 상황에서는 답이 없는 것보다 그럴듯한 오답이 위험합니다. 그래서 답변을 바로 내보내지 않고 수치, 조치 조건, 출처를 근거와 대조합니다. 끝내 확인되지 않으면 원인을 단정하지 않고 확인된 관측만 안내합니다.

![메모리 89%는 재시작 기준 90%에 미달한다고 안내하는 진단 화면](doc/images/diagnosis.png)

<sub>Claude로 진단하고 저장한 답변입니다. 모니터링 값은 예제 데이터입니다.</sub>

**기술:** Python · FastAPI · LangGraph · MCP · Claude API · SQLite · SSE · Vue 3 · pytest · GitHub Actions

## 결과

실제 Claude로 같은 질문 3개를 2번씩, 버전마다 6건 진단한 기록입니다(2026-12-30).

| 항목 | 처음 측정 | 검증 규칙 수정 | 답변 형식 개선 |
|---|---:|---:|---:|
| 검증 통과 | 3/6 | 6/6 | **6/6** |
| 평균 시간 | 30.0초 | 18.2초 | **16.6초** |
| 진단 1건당 비용 | $0.064 | $0.040 | **$0.038** |
| 평균 답변 길이 | - | 1,391자 | **884자** |

통과율만으로는 검증이 느슨한 것인지 알 수 없어, **오류를 심은 답변으로 검증 자체를 시험**했습니다. 틀린 답변 29개를 모두 막았고, 맞는 답변 10개는 모두 통과시켰습니다.

> 소규모 측정이라 일반적인 정확도로 볼 수 없습니다. 심은 오류도 직접 만든 것이므로 실제 오류를 막는 비율과 다를 수 있습니다.

## 해결한 문제

| 문제 | 판단과 해결 | 결과 |
|---|---|---|
| **맞는 답변이 계속 반려됨** | 반려 사유를 기록해 보니 모델이 아니라 코드 규칙의 오류였음. `재시작`이라는 단어가 아니라 실제로 권하는 문장만 검사하도록 수정 | 작성 호출 13회 → 6회, 통과 3/6 → 6/6 |
| **검증 비용을 줄여도 되는지 알 수 없음** | 오류를 심은 시험으로 저렴한 모델과 비교. 비용은 1/18이지만 오류를 놓치고 응답 형식도 깨져 교체하지 않음 | 모델이 막은 비율: Sonnet 24/24, Haiku 50/72 |
| **런북이 늘면 모델에 다 넣을 수 없음** | 벡터 DB를 추가하지 않고 키워드 검색(BM25)으로 후보를 최대 10개로 줄인 뒤 모델이 선택 | 합성 런북 1만 개에서 약 25ms, 정답 포함 24/25 |
| **사용자가 중단해도 모델 호출이 계속됨** | 연결 종료가 그래프의 정리 과정까지 끊는 것이 원인. 그래프를 별도 태스크로 분리해 취소를 끝까지 전달 | 중단하면 실행 중인 모델 요청도 취소 |

원인을 찾은 과정, 다른 선택지, 한계는 [문제 해결 기록](doc/case-studies.md)에 정리했습니다.

## 동작 방식

```mermaid
flowchart LR
    Q["질문"] --> T{"대상 시스템이<br/>분명한가?"}
    T -- 아니요 --> C["사용자에게 확인"]
    T -- 예 --> M["모니터링 조회<br/>(MCP)"]
    M --> R["런북 후보 검색<br/>+ 모델이 근거 선택"]
    R -- 근거 있음 --> W["답변 작성"]
    W --> V{"검증<br/>코드 규칙 → 모델"}
    V -- 반려 --> W
    V -- 통과 --> A["진단 답변"]
    R -- 근거 없음 --> L["확인된 관측만 안내"]
    V -- 계속 실패 --> L
```

| 설계 | 이유 |
|---|---|
| 대상이 모호하면 조사 전에 질문 | 엉뚱한 시스템을 진단하는 것을 막기 위해 |
| 코드 규칙을 먼저, 모델 검증을 나중에 실행 | 수치 비교처럼 명확한 오류는 비용 없이 막기 위해 |
| 같은 지적이 반복되면 재작성 중단 | 나아질 근거 없이 비용만 쓰지 않기 위해 |
| 분류·선택은 Haiku, 작성·검증은 Sonnet | 답변 품질을 좌우하는 단계에만 비용을 쓰기 위해 |
| 모델 백엔드를 환경 변수로 교체 | Claude, OpenAI, Ollama, 모델 없는 테스트용 `fake`를 같은 코드로 실행하기 위해 |

구성 요소와 처리 순서는 [아키텍처 가이드](doc/README.md)에 있습니다.

## 바로 실행하기

API 키 없이 정해진 답변으로 전체 흐름을 볼 수 있습니다. Python 3.11 이상이 필요합니다.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt    # 한글 Windows: 먼저 $env:PYTHONUTF8="1"
python server.py                   # 에이전트 :8100
python web_demo_server.py          # 새 터미널에서 실행 → http://localhost:8600
```

화면에서 `payments-service CPU 급증 원인 진단해줘`라고 물어보세요. 모델 없는 모드는 몇 가지 표현만 알아듣고 답변 형식도 단순합니다.

실제 모델 연결, 환경 변수, API는 [설치·설정·API](doc/setup.md)를 참고하세요.

## 테스트와 측정

| 명령 | 내용 |
|---|---|
| `sh sh/test.sh` | 외부 호출 없는 테스트 800여 개. CI에서 Python 3.11~3.14로 실행 |
| `python -m evaluation.run_report` | 요청별 비용·시간·반려 사유 요약 |
| `python -m evaluation.verifier_check` | 오류를 심은 답변으로 검증 시험. `--run`을 붙이면 모델 호출(비용 발생) |

## 한계와 다음 단계

- **모니터링 값이 고정된 예제 데이터입니다.** 추세나 지속 시간은 알림에 적힌 내용만 알 수 있습니다. 다음 단계는 데모 서비스에 장애를 직접 일으키고 Prometheus로 수집한 값을 진단하는 것입니다.
- 조치를 안내할 뿐 직접 실행하지 않습니다.
- 인증이 없어 로컬 실행을 전제로 합니다.

## 프로젝트 출처

교육용 실습 코드([첫 커밋](https://github.com/InwooLeeme/ai_mini_project/commit/3fb307358af4d9451c3c3c2040b41f6a042cc1ef))에서 시작했습니다. LangGraph 흐름, MCP 서버, 예제 데이터의 뼈대는 그 코드에서 왔습니다. 이후 대상 확인, 런북 검색, 답변 검증, 스트리밍과 중단 처리, Claude 연동, 비용 측정, 테스트와 평가 도구를 추가했습니다. 변경 과정은 [PR 목록](https://github.com/InwooLeeme/ai_mini_project/pulls?q=is%3Apr+is%3Amerged)에서 볼 수 있습니다.

## 문서

| 문서 | 내용 |
|---|---|
| [문제 해결 기록](doc/case-studies.md) | 문제, 원인, 선택, 결과, 한계 |
| [아키텍처 가이드](doc/README.md) | 구성 요소, 처리 흐름, 시퀀스 |
| [설치·설정·API](doc/setup.md) | 실행 방법, 환경 변수, API |
| [답변 검증](doc/answer-validation.md) · [런북 검색](doc/runbook-rag.md) · [대상 확인](doc/target-system-confirmation.md) · [MCP 안전성](doc/mcp-call-safety.md) | 기능별 상세 설계 |
| [평가](evaluation/README.md) | 평가 방법과 LangSmith 비교 |
