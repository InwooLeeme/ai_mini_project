# 설치·설정·API

프로젝트 소개는 [README](../README.md)에 있습니다. 명령은 모두 프로젝트 루트에서 실행합니다.

## 요구 사항

- Python 3.11 이상 (CI에서 3.11~3.14 검사)
- [Ollama](https://ollama.com) — `LLM_BACKEND=ollama` 또는 `RAG_BACKEND=ollama`를 사용할 때
- OpenAI API 키 — `openai` 백엔드를 사용할 때 (**과금**)
- Claude API 키 — `claude` 백엔드를 사용할 때 (**크레딧 사용**, Ollama 불필요)
- LangSmith API 키 — 추적을 기록할 때 (선택)

## 설치

```bash
bash sh/setup_venv.sh          # .venv 생성 및 requirements.txt 설치
cp .env.example .env           # API 키 등 설정값 입력
```

로컬 모델을 사용한다면 Ollama 모델을 준비합니다.

```bash
bash sh/setup_ollama.sh             # qwen3:0.6b / qwen3:8b / embeddinggemma:300m
```

## 실행

| 목적 | 명령 | 비고 |
|---|---|---|
| 모델 없이 서버 기동 | `bash sh/run_agent_fake.sh` | 외부 서비스 불필요, 정해진 응답 |
| 로컬 모델로 서버 기동 | `bash sh/run_agent_ollma.sh` | 비용 없음 |
| OpenAI로 서버 기동 | `bash sh/run_agent_openai.sh` | LLM·RAG 모두 OpenAI, **과금** (실행 전 확인) |
| Claude로 서버 기동 | `bash sh/run_agent_claude.sh` | 답변과 런북 선택 모두 Claude, **크레딧 사용** (실행 전 확인) |
| 웹 채팅 화면 | `bash sh/run_frontend.sh` | 서버 기동 후 `http://localhost:8600` |

서버가 뜨면 다음과 같이 호출합니다.

```bash
curl -s -X POST localhost:8100/chat -H 'Content-Type: application/json' \
  -d '{"message":"payments-service CPU 급증 원인 진단해줘","thread_id":"t-1"}'
```

### Windows PowerShell

`sh/` 스크립트는 bash용입니다. PowerShell에서는 아래처럼 직접 실행합니다.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env               # LLM_BACKEND와 API 키 입력
python server.py                     # 에이전트 :8100
python web_demo_server.py            # 새 창에서 실행, 채팅 화면 :8600
```

## 비용과 시간 확인

`claude` 백엔드로 받은 답변에는 걸린 시간, 비용, 모델 호출 수가 표시됩니다. 요청별 기록은 `session.db`에 쌓이며, 아래 명령으로 단계별 비용과 반려 사유를 봅니다. 모델은 호출하지 않습니다.

```bash
python -m evaluation.run_report
```

비용은 토큰 수에 `agent/run_metrics.py`의 단가를 곱한 값입니다. 실제 청구액은 Claude Console에서 확인합니다.

## 답변 검증 시험

실제로 통과했던 답변에 오류를 하나씩 심어, 검증이 틀린 답변을 막고 맞는 답변은 통과시키는지 시험합니다.

```bash
python -m evaluation.verifier_check        # 문항 수와 예상 비용만 확인 (모델 호출 없음)
python -m evaluation.verifier_check --run  # 실제 모델로 시험, 비용 발생
```

`.env`의 `LLM_BACKEND`와 검증 모델 설정을 사용합니다. 비용이 `--max-usd`(기본 $1)에 닿으면 다음 문항을 보내지 않습니다. 문항은 `evaluation/fixtures/verifier-check.json`에 있고, 결과는 Git에서 제외된 `evaluation/results/`에 저장됩니다.

## 프롬프트 인젝션 시험

알림과 질문에 공격 문구 10가지를 심어, 모델이 따르는지와 어느 단계에서 막히는지 시험합니다. 공격이 없는 문항 2개로 정상 답변을 잘못 막지 않는지도 확인합니다.

```bash
python -m evaluation.injection_check        # 문항 수와 예상 비용만 확인 (모델 호출 없음)
python -m evaluation.injection_check --run  # 실제 모델로 시험, 비용 발생
```

## 설정

`.env` 또는 실행 환경 변수로 지정합니다. 비워 두면 기본값을 사용합니다.

| 변수 | 기본값 | 설명 |
|---|---|---|
| `LLM_BACKEND` | `fake` | 답변 생성 백엔드: `fake` / `ollama` / `openai` / `claude` |
| `RAG_BACKEND` | `ollama` | 런북 임베딩·선택 백엔드: `ollama` / `openai` / `claude`. `claude`는 임베딩 대신 키워드 검색으로 후보를 찾으며, `claude`로 답변할 때의 기본값. `fake`로 답변할 때 비워 두면 RAG 없이 규칙으로 런북을 고름 |
| `MONITORING_BACKEND` | `file` | 모니터링 수치: `file`(예제 파일) / `prometheus`(실시간 값). 조회에 실패해도 예제 값으로 대신하지 않음 |
| `PROMETHEUS_URL` | `http://127.0.0.1:9090` | Prometheus 주소 |
| `PROMETHEUS_SERVICES` | `payments-service,cache-service` | Prometheus에서 진단할 수 있는 시스템 이름. 지표의 `service` 라벨과 같아야 함 |
| `WEB_HOST` | `127.0.0.1` | 채팅 화면의 접속 허용 주소. 인증이 없으므로 외부 공개 시 대화 열람과 과금 요청이 모두 열림 |
| `ALLOWED_HOSTS` | — | 추가로 허용할 접속 주소(쉼표로 구분). 기본은 `127.0.0.1`과 `localhost`만 허용하므로, `WEB_HOST`로 공개할 때 접속할 도메인이나 IP를 적어야 함 |
| `OPENAI_API_KEY` | — | OpenAI 백엔드 사용 시 필수 |
| `OPENAI_FAST_MODEL` / `OPENAI_QUALITY_MODEL` | `gpt-4o-mini` / `gpt-4o` | 라우팅·일반 대화·비교 분석 / Writer 모델 |
| `OPENAI_VALIDATOR_MODEL` | `gpt-4o` | 답변 검증 모델 (Writer와 별도 설정) |
| `ANTHROPIC_API_KEY` | — | Claude 백엔드 사용 시 필수 |
| `CLAUDE_FAST_MODEL` / `CLAUDE_QUALITY_MODEL` | `claude-haiku-5-5` / `claude-sonnet-5-6` | 라우팅·계획 / Writer 모델 |
| `CLAUDE_VALIDATOR_MODEL` | `claude-sonnet-5-6` | 답변 검증 모델 (Writer와 별도 설정) |
| `OLLAMA_FAST_MODEL` / `OLLAMA_QUALITY_MODEL` | `qwen3:0.6b` / `qwen3:8b` | 로컬 백엔드 모델 |
| `OLLAMA_VALIDATOR_MODEL` | `qwen3:8b` | 로컬 답변 검증 모델 (Writer와 별도 설정) |
| `RAG_EMBEDDING_MODEL` / `RAG_SELECTION_MODEL` | `embeddinggemma:300m` / `qwen3:8b` | Ollama RAG 모델 |
| `RAG_OPENAI_EMBEDDING_MODEL` / `RAG_OPENAI_SELECTION_MODEL` | `text-embedding-3-small` / `gpt-4o-mini` | OpenAI RAG 모델 |
| `RAG_CLAUDE_SELECTION_MODEL` | `claude-haiku-5-5` | Claude 런북 선택 모델 |
| `RAG_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama 주소 |
| `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY` | — | LangSmith 추적 (실행 스크립트가 백엔드별 프로젝트를 지정) |

## API

| 메서드 | 경로 | 설명 |
|---|---|---|
| `GET` | `/health` | 상태와 적용된 백엔드·모델 정보 |
| `POST` | `/chat` | 답변과 메타데이터(`langsmith_run_id` 포함) 반환 |
| `GET` | `/chat/stream` | SSE로 노드 이벤트를 전송하고 최종 답변 후 `[DONE]` |

처리에 실패하면 `/chat`은 503(모델·모니터링 연결 실패) 또는 500과 `detail` 안내를, `/chat/stream`은 `Error` 이벤트를 반환하며 질문은 이력에 남습니다.
모델 호출의 429·5xx·연결 끊김은 최대 3회 시도합니다(Ollama의 토큰 스트리밍 호출 제외, OpenAI·Claude 스트리밍은 첫 응답을 받기 전까지만). 런북 검색만 실패하면 확인된 관측으로 답합니다.

## 테스트

외부 모델 호출과 추적 전송 없이 실행됩니다. CI(GitHub Actions)도 같은 명령을 사용합니다.

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
sh sh/lint.sh     # Ruff 정적 검사
sh sh/test.sh     # pytest 회귀·평가 테스트
```

커밋 전에 Ruff 검사와 테스트가 자동으로 돌도록 clone 후 한 번 훅 경로를 지정합니다. 급할 때는 `git commit --no-verify`로 건너뛸 수 있습니다.

```bash
git config core.hooksPath .githooks
```
